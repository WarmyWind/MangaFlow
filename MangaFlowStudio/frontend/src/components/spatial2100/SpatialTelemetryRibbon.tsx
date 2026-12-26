import React, { useEffect, useRef, useState } from 'react';
import { Loader2, Sparkles } from 'lucide-react';
import type { ThemeMode, VisualQaDomainScores } from '../../types/studio';
import { playGlassTick } from './TactileSoundEngine';

export interface SpatialTelemetryRibbonProps {
  /** Overall page QA score (0..100) or null if unaudited. */
  score?: number | null;
  /** Optional explicit health override; inferred from `score` when omitted. */
  healthLevel?: 'green' | 'amber' | 'red' | 'idle' | string;
  /** Optional 4-domain Visual QA breakdown shown as 4 inline micro-dots + hover glass card. */
  domainScores?: VisualQaDomainScores | null;
  /** Optional total defects count on current page. */
  defectsCount?: number;
  /** Optional compact page label (e.g. "P1/24"). */
  pageLabel?: string;
  /** Live Living-Panel count on the current page or project. */
  livingCount?: number;
  /** Optional total panels on current page (displays "2/4" when provided). */
  totalPanels?: number;
  /** Optional loading indicator (e.g. while QA audit is running). */
  loading?: boolean;
  /** Optional explicit ambient RGB triples ("99, 102, 241"); auto-syncs from `--ambient-c1..c3` when omitted. */
  ambientColors?: {
    c1?: string;
    c2?: string;
    c3?: string;
  };
  /** Click handler on the radial QA ring / domain cluster. */
  onInspectQa?: () => void;
  /** Click handler on the Living-Panel chip. */
  onLivingClick?: () => void;
  /** Right-side slot for borderless VisionOS quick tools. */
  rightActions?: React.ReactNode;
  /** Optional explicit theme override; auto-detects `data-theme` when omitted. */
  theme?: ThemeMode;
  className?: string;
}

interface DomainMeta {
  key: keyof Pick<
    VisualQaDomainScores,
    'face_head' | 'body_cybernetics' | 'costume_props' | 'scene_environment'
  >;
  shortLabel: string;
  label: string;
}

const QA_DOMAINS: DomainMeta[] = [
  { key: 'face_head', shortLabel: '脸', label: '脸部与头饰' },
  { key: 'body_cybernetics', shortLabel: '躯', label: '肢体与义体' },
  { key: 'costume_props', shortLabel: '服', label: '服饰与道具' },
  { key: 'scene_environment', shortLabel: '景', label: '场景与光影' },
];

const DEFAULT_SWATCHES: [string, string, string] = [
  '99, 102, 241',
  '168, 85, 247',
  '14, 165, 233',
];

function detectTheme(override?: ThemeMode): ThemeMode {
  if (override) return override;
  if (typeof document === 'undefined') return 'dark';
  return document.documentElement.getAttribute('data-theme') === 'light' ? 'light' : 'dark';
}

function normalizeRgbString(raw: string | null | undefined, fallback: string): string {
  if (!raw) return fallback;
  const nums = raw.match(/\d+(\.\d+)?/g);
  if (nums && nums.length >= 3) {
    return `${Math.round(Number(nums[0]))}, ${Math.round(Number(nums[1]))}, ${Math.round(Number(nums[2]))}`;
  }
  return fallback;
}

function resolveHealth(
  score: number | null | undefined,
  explicit?: string,
): 'green' | 'amber' | 'red' | 'idle' {
  if (explicit === 'green' || explicit === 'amber' || explicit === 'red' || explicit === 'idle') {
    return explicit;
  }
  if (typeof score !== 'number' || !Number.isFinite(score)) return 'idle';
  if (score >= 90) return 'green';
  if (score >= 75) return 'amber';
  return 'red';
}

function scoreDotColor(val: number | undefined): string {
  if (typeof val !== 'number' || !Number.isFinite(val)) return '#94a3b8';
  if (val >= 90) return '#10b981';
  if (val >= 75) return '#f59e0b';
  return '#f43f5e';
}

/**
 * SpatialTelemetryRibbon — Razor-thin (`h-8`) VisionOS floating optical telemetry capsule.
 *
 * Replaces cluttered multi-box QA bars with an animated SVG mini radial QA ring, 4 inline
 * domain micro-dots (with frosted hover breakdown tooltip), live Living-Panel chip, 3-stop
 * page-reactive `--ambient-c1..c3` palette swatch, and a clean right-side slot for borderless tools.
 */
export const SpatialTelemetryRibbon: React.FC<SpatialTelemetryRibbonProps> = ({
  score = null,
  healthLevel,
  domainScores = null,
  defectsCount = 0,
  pageLabel,
  livingCount = 0,
  totalPanels,
  loading = false,
  ambientColors,
  onInspectQa,
  onLivingClick,
  rightActions,
  theme,
  className = '',
}) => {
  const ribbonRef = useRef<HTMLDivElement | null>(null);
  const [resolvedTheme, setResolvedTheme] = useState<ThemeMode>(() => detectTheme(theme));
  const [swatches, setSwatches] = useState<[string, string, string]>(DEFAULT_SWATCHES);
  const [tooltipOpen, setTooltipOpen] = useState(false);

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

  // Sync 3-stop ambient palette swatches dynamically from `--ambient-c1..c3`
  useEffect(() => {
    if (typeof window === 'undefined' || typeof document === 'undefined') return;

    const readSwatches = () => {
      const paletteEl =
        ribbonRef.current?.parentElement?.querySelector?.('[data-ambient-palette]') ??
        document.querySelector('[data-ambient-palette]');
      const srcStyle = paletteEl ? window.getComputedStyle(paletteEl) : null;
      const rootInline = document.documentElement.style;
      const rootStyle = window.getComputedStyle(document.documentElement);

      const c1 = normalizeRgbString(
        ambientColors?.c1 ||
          rootInline.getPropertyValue('--ambient-c1') ||
          srcStyle?.getPropertyValue('--ambient-c1') ||
          rootStyle.getPropertyValue('--ambient-c1'),
        DEFAULT_SWATCHES[0],
      );
      const c2 = normalizeRgbString(
        ambientColors?.c2 ||
          rootInline.getPropertyValue('--ambient-c2') ||
          srcStyle?.getPropertyValue('--ambient-c2') ||
          rootStyle.getPropertyValue('--ambient-c2'),
        DEFAULT_SWATCHES[1],
      );
      const c3 = normalizeRgbString(
        ambientColors?.c3 ||
          rootInline.getPropertyValue('--ambient-c3') ||
          srcStyle?.getPropertyValue('--ambient-c3') ||
          rootStyle.getPropertyValue('--ambient-c3'),
        DEFAULT_SWATCHES[2],
      );

      setSwatches((prev) =>
        prev[0] === c1 && prev[1] === c2 && prev[2] === c3 ? prev : [c1, c2, c3],
      );
    };

    readSwatches();
    const obs =
      typeof MutationObserver !== 'undefined'
        ? new MutationObserver(() => readSwatches())
        : null;
    if (obs) {
      obs.observe(document.documentElement, {
        attributes: true,
        attributeFilter: ['style', 'data-theme'],
      });
      const paletteTarget = document.querySelector('[data-ambient-palette]');
      if (paletteTarget) {
        obs.observe(paletteTarget, {
          attributes: true,
          attributeFilter: ['data-ambient-palette', 'style'],
        });
      }
    }
    const timer = window.setInterval(readSwatches, 700);
    return () => {
      obs?.disconnect();
      window.clearInterval(timer);
    };
  }, [ambientColors?.c1, ambientColors?.c2, ambientColors?.c3]);

  const isLight = resolvedTheme === 'light';
  const health = resolveHealth(score, healthLevel);

  const ringRadius = 7.5;
  const ringCircumference = 2 * Math.PI * ringRadius;
  const clampedScore =
    typeof score === 'number' && Number.isFinite(score)
      ? Math.max(0, Math.min(100, Math.round(score)))
      : null;
  const dashOffset =
    clampedScore !== null
      ? ringCircumference * (1 - clampedScore / 100)
      : ringCircumference * 0.72;

  const ringStroke =
    health === 'green'
      ? '#10b981'
      : health === 'amber'
        ? '#f59e0b'
        : health === 'red'
          ? '#f43f5e'
          : isLight
            ? '#64748b'
            : '#94a3b8';

  const scoreTextColor =
    health === 'green'
      ? isLight
        ? '#065f46'
        : '#6ee7b7'
      : health === 'amber'
        ? isLight
          ? '#92400e'
          : '#fcd34d'
        : health === 'red'
          ? isLight
            ? '#be123c'
            : '#fda4af'
          : 'var(--text-secondary)';

  return (
    <div
      ref={ribbonRef}
      data-testid="spatial-telemetry-ribbon"
      className={`relative h-8 px-2.5 rounded-full border backdrop-blur-xl inline-flex items-center justify-between gap-2 max-w-full select-none transition-colors ${className}`}
      style={{
        backgroundColor: isLight ? 'rgba(255, 255, 255, 0.84)' : 'rgba(13, 17, 29, 0.82)',
        borderColor: isLight ? 'rgba(15, 23, 42, 0.11)' : 'rgba(255, 255, 255, 0.12)',
        boxShadow: isLight
          ? '0 8px 24px rgba(15, 23, 42, 0.09), inset 0 1px 0 rgba(255, 255, 255, 0.96)'
          : '0 10px 28px rgba(0, 0, 0, 0.40), inset 0 1px 0 rgba(255, 255, 255, 0.13)',
      }}
    >
      {/* Left Optical Telemetry Cluster */}
      <div className="flex items-center gap-2 min-w-0">
        {pageLabel && (
          <span className="text-[11px] font-mono font-bold tabular-nums text-studio-text px-1 shrink-0">
            {pageLabel}
          </span>
        )}

        {/* Animated SVG Mini Radial QA Ring + 4 Inline Domain Micro-Dots */}
        <div
          className="relative flex items-center"
          onMouseEnter={() => setTooltipOpen(true)}
          onMouseLeave={() => setTooltipOpen(false)}
          onFocus={() => setTooltipOpen(true)}
          onBlur={() => setTooltipOpen(false)}
        >
          <button
            type="button"
            data-testid="spatial-telemetry-qa-pill"
            onClick={() => {
              if (!onInspectQa) return;
              playGlassTick(1.06);
              onInspectQa();
            }}
            className={`h-6 px-1.5 rounded-full inline-flex items-center gap-1.5 transition-colors outline-none focus-visible:ring-2 focus-visible:ring-indigo-400/80 ${
              onInspectQa
                ? isLight
                  ? 'hover:bg-slate-900/[0.05] cursor-pointer'
                  : 'hover:bg-white/[0.08] cursor-pointer'
                : 'cursor-default'
            }`}
            aria-label={
              clampedScore !== null
                ? `画面质检 ${clampedScore} 分${defectsCount > 0 ? `，${defectsCount} 项待修` : ''}`
                : '画面质检待检'
            }
          >
            {/* Mini Radial Progress Ring */}
            <span className="relative w-4 h-4 flex items-center justify-center shrink-0">
              {loading ? (
                <Loader2 className="w-3.5 h-3.5 animate-spin studio-accent-text" />
              ) : (
                <svg
                  viewBox="0 0 20 20"
                  className="w-4 h-4 -rotate-90 overflow-visible"
                  aria-hidden="true"
                >
                  <circle
                    cx="10"
                    cy="10"
                    r={ringRadius}
                    fill="none"
                    stroke={isLight ? 'rgba(15, 23, 42, 0.10)' : 'rgba(255, 255, 255, 0.12)'}
                    strokeWidth="2.1"
                  />
                  <circle
                    cx="10"
                    cy="10"
                    r={ringRadius}
                    fill="none"
                    stroke={ringStroke}
                    strokeWidth="2.1"
                    strokeLinecap="round"
                    strokeDasharray={ringCircumference}
                    strokeDashoffset={dashOffset}
                    style={{
                      transition: 'stroke-dashoffset 520ms cubic-bezier(0.22, 1, 0.36, 1), stroke 220ms ease',
                      filter:
                        health !== 'idle'
                          ? `drop-shadow(0 0 3px ${ringStroke}88)`
                          : undefined,
                    }}
                  />
                </svg>
              )}
            </span>

            {/* Tabular Score */}
            <span
              className="text-[11px] font-mono font-bold tabular-nums leading-none"
              style={{ color: scoreTextColor }}
            >
              {clampedScore !== null ? `${clampedScore}分` : '未体检'}
            </span>

            {/* 4 Inline Domain Micro-Dots (Face / Body / Costume / Scene) */}
            <span
              aria-hidden="true"
              className="inline-flex items-center gap-[3.5px] pl-1 ml-0.5 border-l border-studio-border"
            >
              {QA_DOMAINS.map((d) => {
                const val = domainScores?.[d.key];
                const dotColor = scoreDotColor(val);
                return (
                  <span
                    key={d.key}
                    className="w-[6px] h-[6px] rounded-full transition-transform duration-150"
                    style={{
                      backgroundColor: dotColor,
                      boxShadow:
                        typeof val === 'number' && val < 90
                          ? `0 0 6px ${dotColor}`
                          : undefined,
                    }}
                  />
                );
              })}
            </span>
          </button>

          {/* Frosted Glass Hover Tooltip Breakdown */}
          {tooltipOpen && (
            <div
              role="tooltip"
              data-testid="spatial-telemetry-qa-tooltip"
              className="pointer-events-none absolute top-full left-0 mt-2 z-50 w-52 rounded-xl border p-2.5 backdrop-blur-2xl"
              style={{
                backgroundColor: isLight
                  ? 'rgba(255, 255, 255, 0.96)'
                  : 'rgba(13, 18, 32, 0.94)',
                borderColor: isLight
                  ? 'rgba(15, 23, 42, 0.12)'
                  : 'rgba(255, 255, 255, 0.15)',
                boxShadow: isLight
                  ? '0 14px 36px rgba(15, 23, 42, 0.14), inset 0 1px 0 rgba(255,255,255,0.98)'
                  : '0 18px 44px rgba(0, 0, 0, 0.58), inset 0 1px 0 rgba(255,255,255,0.14)',
              }}
            >
              <div className="flex items-center justify-between text-[10.5px] font-semibold text-studio-text pb-1.5 mb-1.5 border-b border-studio-border">
                <span>4 域画面质检遥测</span>
                <span className="font-mono tabular-nums" style={{ color: scoreTextColor }}>
                  {clampedScore !== null ? `${clampedScore}/100` : '待检'}
                </span>
              </div>
              <div className="space-y-1">
                {QA_DOMAINS.map((d) => {
                  const val = domainScores?.[d.key];
                  const dotColor = scoreDotColor(val);
                  return (
                    <div
                      key={d.key}
                      className="flex items-center justify-between gap-2 text-[10.5px]"
                    >
                      <span className="flex items-center gap-1.5 text-studio-secondary">
                        <span
                          className="w-1.5 h-1.5 rounded-full shrink-0"
                          style={{ backgroundColor: dotColor }}
                        />
                        <span>{d.label}</span>
                      </span>
                      <span className="font-mono font-semibold tabular-nums text-studio-text">
                        {typeof val === 'number' ? `${Math.round(val)}` : '—'}
                      </span>
                    </div>
                  );
                })}
              </div>
              {defectsCount > 0 && (
                <div className="mt-1.5 pt-1.5 border-t border-studio-border text-[10px] studio-amber-text font-medium">
                  发现 {defectsCount} 处可定向精修细节
                </div>
              )}
            </div>
          )}
        </div>

        {/* Hairline Divider */}
        <span aria-hidden="true" className="h-3.5 w-px bg-studio-border shrink-0" />

        {/* Live Living-Panel Count Chip */}
        <button
          type="button"
          data-testid="spatial-telemetry-living-chip"
          onClick={() => {
            if (!onLivingClick) return;
            playGlassTick(1.1);
            onLivingClick();
          }}
          className={`h-6 px-2 rounded-full inline-flex items-center gap-1 text-[10.5px] font-semibold tabular-nums transition-colors shrink-0 ${
            livingCount > 0 ? 'studio-badge-indigo' : 'text-studio-muted'
          } ${onLivingClick ? 'cursor-pointer hover:brightness-110' : 'cursor-default'}`}
          title={
            livingCount > 0
              ? `当前已激活 ${livingCount} 个原位动态格`
              : '暂未配置动态格'
          }
        >
          <Sparkles className="w-3 h-3 shrink-0" />
          <span>
            {typeof totalPanels === 'number' && totalPanels > 0
              ? `${livingCount}/${totalPanels} 动态格`
              : `${livingCount} 动态格`}
          </span>
        </button>

        {/* 3-Stop Optical Ambient Palette Swatch Strip synced to --ambient-c1..c3 */}
        <div
          data-testid="spatial-telemetry-palette-swatch"
          title="当前页自适应光晕色谱 (--ambient-c1..c3)"
          className="hidden sm:inline-flex items-center gap-1 px-1.5 h-5 rounded-full border shrink-0"
          style={{
            backgroundColor: isLight
              ? 'rgba(15, 23, 42, 0.035)'
              : 'rgba(255, 255, 255, 0.045)',
            borderColor: isLight
              ? 'rgba(15, 23, 42, 0.08)'
              : 'rgba(255, 255, 255, 0.09)',
          }}
        >
          <span className="inline-flex items-center -space-x-1">
            {swatches.map((rgb, idx) => (
              <span
                key={idx}
                className="w-2.5 h-2.5 rounded-full border transition-colors duration-700"
                style={{
                  backgroundColor: `rgb(${rgb})`,
                  borderColor: isLight ? '#ffffff' : '#0b0f1c',
                  boxShadow: `0 0 6px rgba(${rgb}, 0.55)`,
                }}
              />
            ))}
          </span>
          <span
            className="w-5 h-1 rounded-full transition-all duration-700"
            style={{
              background: `linear-gradient(90deg, rgb(${swatches[0]}), rgb(${swatches[1]}), rgb(${swatches[2]}))`,
            }}
          />
        </div>
      </div>

      {/* Right-Side Borderless VisionOS Quick Tools Slot */}
      {rightActions && (
        <div className="flex items-center gap-1 pl-2 border-l border-studio-border shrink-0">
          {rightActions}
        </div>
      )}
    </div>
  );
};
