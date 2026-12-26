import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowLeftRight,
  Expand,
  LayoutGrid,
  Loader2,
  Moon,
  Sparkles,
  Sun,
  X,
} from 'lucide-react';
import type { PageMoodId, PageScene, PageTemplateOption } from '../types/studio';

type TemplateCategoryFilter = 'all' | 'koma_diagonal' | 'lyrical' | 'standard';

const TEMPLATE_CATEGORY_TABS: { id: TemplateCategoryFilter; label: string }[] = [
  { id: 'all', label: '全部版式' },
  { id: 'koma_diagonal', label: '斜切张力' },
  { id: 'lyrical', label: '抒情留白' },
  { id: 'standard', label: '经典常规' },
];

const MOOD_OPTIONS: {
  id: PageMoodId;
  label: string;
  desc: string;
  swatch: string;
  icon: React.ReactNode;
}[] = [
  {
    id: 'present',
    label: '日常白底',
    desc: '经典出版白底黑框',
    swatch: 'bg-white border-slate-400',
    icon: <Sun className="w-3 h-3" />,
  },
  {
    id: 'flashback',
    label: '回忆黑底',
    desc: '深暗黑纸反白框',
    swatch: 'bg-[#181a20] border-slate-500',
    icon: <Moon className="w-3 h-3" />,
  },
  {
    id: 'time_bridge',
    label: '跨时代暗金',
    desc: '岁月回忆暖暗金纸',
    swatch: 'bg-[#211d17] border-amber-400',
    icon: <Sparkles className="w-3 h-3" />,
  },
];

export interface LayoutDirectorControlsProps {
  scene: PageScene | null;
  selectedPanelId: string | null;
  templates: PageTemplateOption[];
  busy: boolean;
  swapSourcePanelId: string | null;
  compact?: boolean;
  onApplyTemplate: (templateId: string) => void;
  onToggleSwapMode: () => void;
  onUpdatePageStyle: (patch: {
    page_mood?: PageMoodId;
    border_width?: number;
    gutter_scale?: number;
    panel_bleed_map?: Record<string, boolean>;
  }) => void;
}

export const LayoutDirectorControls: React.FC<LayoutDirectorControlsProps> = ({
  scene,
  selectedPanelId,
  templates,
  busy,
  swapSourcePanelId,
  compact = false,
  onApplyTemplate,
  onToggleSwapMode,
  onUpdatePageStyle,
}) => {
  const [catFilter, setCatFilter] = useState<TemplateCategoryFilter>('all');

  const filteredTemplates = useMemo(() => {
    if (catFilter === 'all') return templates;
    return templates.filter((t) => {
      const cat =
        t.category ||
        (t.has_diagonal || t.slots?.some((s) => s.is_polygon || (s.polygon_norm && s.polygon_norm.length >= 3))
          ? 'koma_diagonal'
          : 'standard');
      return cat === catFilter;
    });
  }, [catFilter, templates]);

  const hasDiagonalOrLyrical = useMemo(
    () =>
      templates.some(
        (t) =>
          t.category === 'koma_diagonal' ||
          t.category === 'lyrical' ||
          t.has_diagonal ||
          t.slots?.some((s) => s.is_polygon),
      ),
    [templates],
  );

  if (!scene) return null;

  const currentMood = (scene.page_mood || 'present') as PageMoodId;
  const currentBorder = typeof scene.border_width === 'number' ? scene.border_width : 4;
  const currentGutter = typeof scene.gutter_scale === 'number' ? scene.gutter_scale : 1.0;
  const bleedMap: Record<string, boolean> = { ...(scene.panel_bleed_map || {}) };
  for (const p of scene.panels) {
    if (typeof bleedMap[p.id] !== 'boolean') bleedMap[p.id] = Boolean(p.bleed);
  }
  const activePanelId = selectedPanelId || scene.panels[0]?.id || null;
  const activePanelBleed = activePanelId ? Boolean(bleedMap[activePanelId]) : false;

  return (
    <div className="space-y-3">
      {/* 1. Page Mood 3-Pill Bar */}
      <div className="space-y-1.5">
        <div className="flex items-center justify-between text-[11px]">
          <span className="font-semibold text-studio-text">页氛围底色 (Page Mood)</span>
          <span className="text-[10px] text-studio-muted">画布与导出 1:1 同步</span>
        </div>
        <div className="grid grid-cols-3 gap-1.5">
          {MOOD_OPTIONS.map((m) => {
            const active = currentMood === m.id;
            return (
              <button
                key={m.id}
                type="button"
                data-testid={`mood-pill-${m.id}`}
                disabled={busy}
                onClick={() => onUpdatePageStyle({ page_mood: m.id })}
                title={m.desc}
                className={`h-8 px-2 rounded-lg border text-[11px] font-medium flex items-center justify-center gap-1.5 transition disabled:opacity-50 ${
                  active
                    ? 'bg-indigo-600 border-indigo-500 text-white shadow-sm'
                    : 'bg-studio-surface hover:bg-studio-hover border-studio-border text-studio-text'
                }`}
              >
                <span className={`w-2.5 h-2.5 rounded-full border shrink-0 ${m.swatch}`} />
                <span className="truncate">{m.label}</span>
              </button>
            );
          })}
        </div>
      </div>

      {/* 2. Panel Swap (2-Click A <-> B) & Selected Panel Full-Bleed */}
      <div className="grid grid-cols-2 gap-1.5">
        <button
          type="button"
          data-testid="layout-swap-mode-btn"
          disabled={busy || scene.panels.length < 2}
          onClick={onToggleSwapMode}
          className={`h-8 px-2.5 rounded-lg border text-[11px] font-semibold flex items-center justify-center gap-1.5 transition disabled:opacity-45 ${
            swapSourcePanelId !== null
              ? 'bg-amber-600 border-amber-500 text-white shadow-sm'
              : 'studio-soft-indigo-btn'
          }`}
        >
          <ArrowLeftRight className="w-3.5 h-3.5 shrink-0" />
          <span className="truncate">
            {swapSourcePanelId !== null ? '取消互换' : '互换画格 (A↔B)'}
          </span>
        </button>

        <button
          type="button"
          data-testid="layout-bleed-toggle"
          disabled={busy || !activePanelId}
          onClick={() => {
            if (!activePanelId) return;
            onUpdatePageStyle({
              panel_bleed_map: {
                ...bleedMap,
                [activePanelId]: !activePanelBleed,
              },
            });
          }}
          title="切换当前选中分格满出血无边框破格效果"
          className={`h-8 px-2.5 rounded-lg border text-[11px] font-medium flex items-center justify-center gap-1.5 transition disabled:opacity-45 ${
            activePanelBleed
              ? 'bg-emerald-600 border-emerald-500 text-white shadow-sm'
              : 'bg-studio-surface hover:bg-studio-hover border-studio-border text-studio-text'
          }`}
        >
          <Expand className="w-3.5 h-3.5 shrink-0" />
          <span className="truncate">
            {activePanelBleed ? `破框满出血 ✓` : `满出血破框`}
          </span>
        </button>
      </div>

      {/* 3. Frame Border Weight & Gutter Scale Sliders */}
      <div className="grid grid-cols-2 gap-2.5 rounded-lg bg-studio-surface/75 border border-studio-border p-2.5">
        <label className="space-y-1">
          <div className="flex items-center justify-between text-[10.5px]">
            <span className="text-studio-secondary">框线粗细</span>
            <span className="font-mono font-semibold text-studio-text">{currentBorder}px</span>
          </div>
          <input
            type="range"
            data-testid="layout-border-slider"
            min={0}
            max={14}
            step={1}
            disabled={busy}
            value={currentBorder}
            onChange={(e) => onUpdatePageStyle({ border_width: Number(e.target.value) })}
            className="studio-range w-full"
          />
        </label>

        <label className="space-y-1">
          <div className="flex items-center justify-between text-[10.5px]">
            <span className="text-studio-secondary">格距比例</span>
            <span className="font-mono font-semibold text-studio-text">
              {currentGutter.toFixed(1)}x
            </span>
          </div>
          <input
            type="range"
            data-testid="layout-gutter-slider"
            min={0.5}
            max={1.8}
            step={0.1}
            disabled={busy}
            value={currentGutter}
            onChange={(e) => onUpdatePageStyle({ gutter_scale: Number(e.target.value) })}
            className="studio-range w-full"
          />
        </label>
      </div>

      {/* 4. Visual Mini-SVG Layout Template Gallery (Supports True Diagonal / Trapezoid Polygons!) */}
      {templates.length > 0 && (
        <div className="space-y-1.5">
          <div className="flex items-center justify-between text-[11px] gap-2 flex-wrap">
            <span className="font-semibold text-studio-text flex items-center gap-1">
              <LayoutGrid className="w-3.5 h-3.5 studio-accent-text" />
              <span>一键切换分镜版式（保留已有画面）</span>
            </span>
            {busy && <Loader2 className="w-3.5 h-3.5 animate-spin studio-accent-text" />}
          </div>

          {hasDiagonalOrLyrical && (
            <div
              data-testid="layout-template-category-tabs"
              className="flex items-center gap-1 flex-wrap"
            >
              {TEMPLATE_CATEGORY_TABS.map((tab) => {
                const selected = catFilter === tab.id;
                return (
                  <button
                    key={tab.id}
                    type="button"
                    data-testid={`layout-cat-${tab.id}`}
                    onClick={() => setCatFilter(tab.id)}
                    className={`h-6 px-2 rounded-md border text-[10px] font-semibold transition ${
                      selected
                        ? 'studio-badge-indigo'
                        : 'bg-studio-surface hover:bg-studio-hover border-studio-border text-studio-secondary'
                    }`}
                  >
                    {tab.label}
                  </button>
                );
              })}
            </div>
          )}

          <div
            className={`grid gap-1.5 max-h-[224px] overflow-y-auto studio-scroll pr-0.5 ${
              compact ? 'grid-cols-3' : 'grid-cols-4'
            }`}
          >
            {filteredTemplates.map((tpl) => {
              const active = scene.template_id === tpl.id;
              const isDiag = Boolean(
                tpl.has_diagonal ||
                  tpl.category === 'koma_diagonal' ||
                  tpl.slots?.some((s) => s.is_polygon),
              );
              const isLyrical = tpl.category === 'lyrical';
              return (
                <button
                  key={tpl.id}
                  type="button"
                  data-testid={`layout-template-${tpl.id}`}
                  data-has-diagonal={isDiag ? '1' : '0'}
                  disabled={busy}
                  onClick={() => onApplyTemplate(tpl.id)}
                  title={`${tpl.name} (${tpl.panel_count} 格)${tpl.description ? ` — ${tpl.description}` : ''}`}
                  className={`relative p-1.5 rounded-lg border flex flex-col items-center gap-1 transition disabled:opacity-50 ${
                    active
                      ? 'bg-indigo-600/15 border-indigo-500 ring-1 ring-indigo-500/40'
                      : 'bg-studio-surface hover:bg-studio-hover border-studio-border'
                  }`}
                >
                  {(isDiag || isLyrical) && (
                    <span
                      className={`absolute top-1 right-1 px-1 py-0.2 rounded text-[8px] font-bold leading-tight ${
                        isDiag ? 'studio-badge-amber' : 'studio-badge-emerald'
                      }`}
                    >
                      {isDiag ? '斜切' : '留白'}
                    </span>
                  )}
                  <svg
                    viewBox="0 0 42 58"
                    className="w-9 h-12 rounded-[3px] bg-white border border-slate-400/70 shadow-sm shrink-0"
                  >
                    {(tpl.slots || []).map((s, idx) => {
                      const polyNorm = s.polygon_norm;
                      if (Array.isArray(polyNorm) && polyNorm.length >= 3) {
                        const pointsStr = polyNorm
                          .map(([nx, ny]) => `${(2 + nx * 38).toFixed(2)},${(2 + ny * 54).toFixed(2)}`)
                          .join(' ');
                        return (
                          <polygon
                            key={idx}
                            points={pointsStr}
                            fill={active ? '#6366f1' : isDiag ? '#d97706' : '#334155'}
                            fillOpacity={active ? 0.38 : isDiag ? 0.24 : 0.22}
                            stroke={active ? '#4f46e5' : isDiag ? '#92400e' : '#1e293b'}
                            strokeWidth={1.05}
                            strokeLinejoin="round"
                          />
                        );
                      }
                      return (
                        <rect
                          key={idx}
                          x={2 + s.x * 38}
                          y={2 + s.y * 54}
                          width={Math.max(2, s.w * 38 - 1.2)}
                          height={Math.max(2, s.h * 54 - 1.2)}
                          rx={1}
                          fill={active ? '#6366f1' : isLyrical ? '#059669' : '#334155'}
                          fillOpacity={active ? 0.35 : 0.22}
                          stroke={active ? '#4f46e5' : isLyrical ? '#047857' : '#1e293b'}
                          strokeWidth={1}
                        />
                      );
                    })}
                  </svg>
                  <span className="text-[9.5px] font-medium text-studio-text truncate w-full text-center leading-tight">
                    {tpl.name}
                  </span>
                </button>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
};

interface LayoutDirectorPopoverProps extends LayoutDirectorControlsProps {
  open: boolean;
  onClose: () => void;
}

export const LayoutDirectorPopover: React.FC<LayoutDirectorPopoverProps> = ({
  open,
  onClose,
  ...rest
}) => {
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open) return;
    const onKeyCapture = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        e.stopPropagation();
        onClose();
      }
    };
    window.addEventListener('keydown', onKeyCapture, true);
    return () => window.removeEventListener('keydown', onKeyCapture, true);
  }, [open, onClose]);

  if (!open || !rest.scene) return null;

  return (
    <div
      ref={ref}
      data-testid="layout-director-popover"
      className="absolute bottom-[68px] left-1/2 -translate-x-1/2 z-30 w-[440px] max-w-[calc(100%-24px)] rounded-2xl bg-studio-panel border border-studio-borderStrong shadow-float p-3.5 space-y-2.5"
    >
      <div className="flex items-center justify-between gap-2 pb-1.5 border-b border-studio-border">
        <div className="flex items-center gap-1.5">
          <LayoutGrid className="w-4 h-4 studio-accent-text" />
          <span className="text-xs font-semibold text-studio-text">
            版面导演 · 第 {rest.scene.page} 页
          </span>
        </div>
        <button
          type="button"
          data-testid="layout-director-close-btn"
          onClick={onClose}
          className="w-6 h-6 rounded-md hover:bg-studio-surface flex items-center justify-center text-studio-muted hover:text-studio-text"
        >
          <X className="w-3.5 h-3.5" />
        </button>
      </div>

      <LayoutDirectorControls {...rest} />
    </div>
  );
};
