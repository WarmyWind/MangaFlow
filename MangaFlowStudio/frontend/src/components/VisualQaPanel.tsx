import React from 'react';
import {
  AlertTriangle,
  BookOpen,
  CheckCircle2,
  Columns2,
  Film,
  Loader2,
  Pin,
  RotateCcw,
  ScanEye,
  ShieldCheck,
  Sparkles,
  Wrench,
} from 'lucide-react';
import { SpatialTelemetryRibbon } from './spatial2100';
import type {
  PageVisualQaReport,
  PanelVisualQaReport,
  VisualQaDefect,
  VisualQaDomainScores,
} from '../types/studio';

export const FOUR_DOMAINS: {
  key: keyof Pick<
    VisualQaDomainScores,
    'face_head' | 'body_cybernetics' | 'costume_props' | 'scene_environment'
  >;
  label: string;
  shortLabel: string;
  tip: string;
}[] = [
  { key: 'face_head', label: '面部', shortLabel: '面部', tip: '瞳色一致、表情自然、无多余发饰或崩脸' },
  { key: 'body_cybernetics', label: '全身关节', shortLabel: '全身关节', tip: '手部手指、肢体比例、机械关节与颈部结构一致' },
  { key: 'costume_props', label: '服饰道具', shortLabel: '服饰道具', tip: '服装剪裁、领结配饰与跨格道具造型稳定' },
  { key: 'scene_environment', label: '场景光影', shortLabel: '场景光影', tip: '同场景色温光线连续、无伪文字/水印杂点' },
];

export function qaScoreToneClass(score: number | null | undefined): string {
  if (typeof score !== 'number' || Number.isNaN(score)) return 'qa-pill-idle';
  if (score >= 90) return 'qa-pill-green';
  if (score >= 75) return 'qa-pill-amber';
  return 'qa-pill-red';
}

export function qaScoreDotClass(score: number | null | undefined): string {
  if (typeof score !== 'number' || Number.isNaN(score)) return 'bg-slate-400';
  if (score >= 90) return 'bg-emerald-500';
  if (score >= 75) return 'bg-amber-500';
  return 'bg-rose-500';
}

export function domainLabelZh(domain: string): string {
  switch (domain) {
    case 'face_head':
      return '面部';
    case 'body_cybernetics':
      return '全身关节';
    case 'costume_props':
      return '服饰道具';
    case 'scene_environment':
      return '场景光影';
    case 'artifact_hygiene':
      return '画面纯净度';
    default:
      return domain || '画面';
  }
}

interface DomainHealthPillsProps {
  domainScores?: VisualQaDomainScores | null;
  compact?: boolean;
  testIdPrefix?: string;
}

export const DomainHealthPills: React.FC<DomainHealthPillsProps> = ({
  domainScores,
  compact = false,
  testIdPrefix = 'qa-domain-pill',
}) => {
  return (
    <div className={`grid ${compact ? 'grid-cols-2 gap-1.5' : 'grid-cols-2 sm:grid-cols-4 gap-1.5'}`}>
      {FOUR_DOMAINS.map((dom) => {
        const val = domainScores ? domainScores[dom.key] : undefined;
        const scoreNum = typeof val === 'number' ? Math.round(val) : null;
        return (
          <div
            key={dom.key}
            data-testid={`${testIdPrefix}-${dom.key}`}
            title={`${dom.label}：${scoreNum !== null ? `${scoreNum} 分` : '待质检'} — ${dom.tip}`}
            className={`rounded-lg flex items-center justify-between gap-1 whitespace-nowrap transition ${
              compact ? 'px-2 py-1 text-[10.5px]' : 'px-2 py-1 text-[11px]'
            } ${qaScoreToneClass(scoreNum)}`}
          >
            <span className="flex items-center gap-1 min-w-0">
              <span className={`w-1.5 h-1.5 rounded-full shrink-0 ${qaScoreDotClass(scoreNum)}`} />
              <span className="font-medium">{dom.shortLabel}</span>
            </span>
            <span className="font-mono font-bold shrink-0">{scoreNum !== null ? scoreNum : '--'}</span>
          </div>
        );
      })}
    </div>
  );
};

// ============================================================================
// Top Page QA Health Bar (Canvas Stage Header)
// ============================================================================

interface PageQaHealthBarProps {
  pageNum: number;
  totalPages: number;
  pageReport: PageVisualQaReport | null;
  busyPageQa: boolean;
  busyRepair: boolean;
  hasFlaggedPanel?: boolean;
  pinboardOpen?: boolean;
  livingCount?: number;
  totalPanels?: number;
  onRunPageQa: () => void;
  onOpenReader?: () => void;
  onOpenFilmstripWall?: () => void;
  onTogglePinboard?: () => void;
  onOpenExportModal: () => void;
  onRepairFlaggedPanel?: () => void;
}

export function QaReviewItems({
  dimensions,
  passed,
  compact = false,
}: {
  dimensions?: string[];
  passed?: boolean;
  compact?: boolean;
}) {
  const [expanded, setExpanded] = React.useState(false);
  if (!dimensions?.length) return null;
  if (compact) {
    return (
      <div data-testid="qa-review-items" className="relative inline-flex items-center">
        <button
          type="button"
          onClick={() => setExpanded((v) => !v)}
          title={`待人工抽检项：${dimensions.join('、')}`}
          className="h-6 px-2 rounded-full studio-badge-amber text-[10.5px] font-medium inline-flex items-center gap-1 whitespace-nowrap hover:brightness-110 transition"
        >
          <span>待人工抽检项</span>
          <span className="font-mono text-[10px] opacity-85">({dimensions.length})</span>
        </button>
        {expanded && (
          <div className="absolute right-0 top-7 z-40 w-64 rounded-xl spatial-popover border border-studio-borderStrong p-2.5 shadow-lg space-y-1.5">
            <div className="text-[11px] font-semibold text-studio-text">
              {passed ? '已测基础项通过（建议抽检未测维度）' : '建议人工抽检以下维度'}
            </div>
            <div className="flex flex-wrap gap-1">
              {dimensions.map((item) => (
                <span key={item} className="rounded-md px-1.5 py-0.5 text-[10.5px] studio-badge-amber">
                  {item}
                </span>
              ))}
            </div>
          </div>
        )}
      </div>
    );
  }
  return (
    <div data-testid="qa-review-items" className="w-full flex flex-wrap items-center gap-x-2 gap-y-1 text-[12px] leading-5">
      {passed && <strong className="text-studio-text">已测基础项通过（建议抽检未测维度）</strong>}
      <span className="font-medium text-studio-secondary">待人工抽检项</span>
      {dimensions.map((item) => (
        <span key={item} className="rounded-md px-1.5 studio-badge-amber">{item}</span>
      ))}
    </div>
  );
}

export const PageQaHealthBar: React.FC<PageQaHealthBarProps> = ({
  pageNum,
  totalPages,
  pageReport,
  busyPageQa,
  busyRepair,
  hasFlaggedPanel = false,
  pinboardOpen = false,
  livingCount = 0,
  totalPanels,
  onRunPageQa,
  onOpenReader,
  onOpenFilmstripWall,
  onTogglePinboard,
  onOpenExportModal: _onOpenExportModal,
  onRepairFlaggedPanel,
}) => {
  const score = pageReport ? Math.round(pageReport.score ?? pageReport.average_score) : null;

  return (
    <div
      data-testid="page-qa-health-bar"
      className="px-2.5 xl:px-3 py-1 spatial-glass border-b border-studio-border flex flex-col gap-1 shrink-0 overflow-visible relative z-20"
    >
      <span className="sr-only">
        {FOUR_DOMAINS.map((dom) => (
          <span key={dom.key} data-testid={`topbar-qa-pill-${dom.key}`}>
            {dom.label}:{pageReport?.domain_scores?.[dom.key] ?? '--'}
          </span>
        ))}
      </span>

      <SpatialTelemetryRibbon
        className="w-full"
        pageLabel={`P${pageNum}/${Math.max(1, totalPages)}`}
        score={score}
        domainScores={pageReport?.domain_scores || null}
        defectsCount={pageReport?.defects?.length || 0}
        livingCount={livingCount}
        totalPanels={totalPanels}
        loading={busyPageQa}
        onInspectQa={onRunPageQa}
        onLivingClick={onOpenReader}
        rightActions={
          <div className="flex items-center gap-0.5 shrink-0">
            {onOpenReader && (
              <button
                type="button"
                data-testid="open-reader-btn"
                onClick={onOpenReader}
                title="沉浸阅读模式 — 双页对开 / 单页 / 手机条漫预览 (快捷键 V)"
                className="h-7 px-2 rounded-full hover:bg-studio-surface/85 text-[11px] font-medium text-studio-secondary hover:text-studio-text flex items-center gap-1 whitespace-nowrap active:scale-[0.96] transition"
              >
                <BookOpen className="w-3 h-3 studio-accent-text" />
                <span className="hidden xl:inline">阅读</span>
              </button>
            )}

            {onOpenFilmstripWall && (
              <button
                type="button"
                data-testid="open-filmstrip-btn"
                onClick={onOpenFilmstripWall}
                title="全书分镜墙与全书四维体检 (快捷键 G)"
                className="h-7 px-2 rounded-full hover:bg-studio-surface/85 text-[11px] font-medium text-studio-secondary hover:text-studio-text flex items-center gap-1 whitespace-nowrap active:scale-[0.96] transition"
              >
                <Film className="w-3 h-3 studio-accent-text" />
                <span className="hidden lg:inline">全书墙</span>
              </button>
            )}

            {onTogglePinboard && (
              <button
                type="button"
                data-testid="toggle-pinboard-btn"
                onClick={onTogglePinboard}
                title="浮动人设对照板 — 三视图与配色锁 (快捷键 R)"
                className={`h-7 px-2 rounded-full text-[11px] font-medium flex items-center gap-1 whitespace-nowrap active:scale-[0.96] transition ${
                  pinboardOpen
                    ? 'studio-badge-indigo'
                    : 'hover:bg-studio-surface/85 text-studio-secondary hover:text-studio-text'
                }`}
              >
                <Pin className="w-3 h-3" />
                <span className="hidden lg:inline">人设板</span>
              </button>
            )}

            <div className="w-px h-3.5 bg-studio-border mx-1 shrink-0" />

            <button
              type="button"
              data-testid="page-qa-run-btn"
              disabled={busyPageQa || busyRepair}
              onClick={onRunPageQa}
              className="h-7 px-2.5 rounded-full studio-soft-indigo-btn text-[11px] font-semibold flex items-center gap-1 whitespace-nowrap disabled:opacity-50 active:scale-[0.96]"
            >
              {busyPageQa ? (
                <Loader2 className="w-3 h-3 animate-spin" />
              ) : (
                <ScanEye className="w-3.5 h-3.5" />
              )}
              <span className="hidden 2xl:inline">{busyPageQa ? '质检中…' : '全页四维质检'}</span>
              <span className="2xl:hidden">{busyPageQa ? '质检中…' : '全页质检'}</span>
            </button>

            {hasFlaggedPanel && onRepairFlaggedPanel && (
              <button
                type="button"
                data-testid="topbar-qa-repair-btn"
                disabled={busyRepair || busyPageQa}
                onClick={onRepairFlaggedPanel}
                className="h-7 px-2.5 rounded-full bg-amber-700 hover:bg-amber-600 text-white text-[11px] font-semibold flex items-center gap-1 whitespace-nowrap shadow-sm disabled:opacity-50 active:scale-[0.96] transition"
              >
                {busyRepair ? (
                  <Loader2 className="w-3 h-3 animate-spin" />
                ) : (
                  <Wrench className="w-3 h-3" />
                )}
                <span className="hidden 2xl:inline">AI 一键定向修复</span>
                <span className="2xl:hidden">一键修复</span>
              </button>
            )}

            <QaReviewItems
              dimensions={pageReport?.unverified_dimensions}
              passed={pageReport?.passed}
              compact
            />
          </div>
        }
      />
    </div>
  );
};

// ============================================================================
// Right Inspector 4-Domain Visual QA & 1-Click Auto-Repair Card
// ============================================================================

interface PanelVisualQaCardProps {
  panelId: string;
  score: number | null;
  domainScores?: VisualQaDomainScores | null;
  defects?: VisualQaDefect[];
  summary?: string;
  unverifiedDimensions?: string[];
  passed?: boolean | null;
  report?: PanelVisualQaReport | null;
  busyPanelQa: boolean;
  busyPageQa: boolean;
  busyRepair: boolean;
  hasRepairComparison: boolean;
  rollbackVersion?: number | null;
  onRunPanelQa: () => void;
  onRunPageQa: () => void;
  onRunAutoRepair: () => void;
  onOpenComparison?: () => void;
  onQuickRollback?: () => void;
}

export const PanelVisualQaCard: React.FC<PanelVisualQaCardProps> = ({
  panelId,
  score,
  domainScores,
  defects = [],
  summary,
  unverifiedDimensions,
  passed,
  report,
  busyPanelQa,
  busyPageQa,
  busyRepair,
  hasRepairComparison,
  rollbackVersion,
  onRunPanelQa,
  onRunPageQa,
  onRunAutoRepair,
  onOpenComparison,
  onQuickRollback,
}) => {
  const effectiveScore =
    typeof report?.score === 'number'
      ? Math.round(report.score)
      : typeof score === 'number'
        ? Math.round(score)
        : null;
  const effectiveDomains = report?.domain_scores || domainScores || null;
  const effectiveDefects = report?.defects || defects || [];
  const effectiveSummary = report?.summary || summary || '';
  const unverified = report?.unverified_dimensions ?? unverifiedDimensions;
  const measuredPassed = report?.passed ?? passed ?? false;
  const anyBusy = busyPanelQa || busyPageQa || busyRepair;

  return (
    <div
      data-testid="panel-visual-qa-card"
      data-glow-card=""
      className="rounded-xl spatial-inspector-card border border-studio-border p-3 space-y-2.5"
    >
      {/* Header Row */}
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 min-w-0">
          <ShieldCheck className="w-4 h-4 studio-accent-text shrink-0" />
          <span className="text-[12px] font-semibold text-studio-text truncate">
            四维 AI 视觉质检 ({panelId})
          </span>
        </div>
        <span
          data-testid="panel-qa-score-pill"
          className={`px-2 py-0.5 rounded-full text-[11px] font-mono font-bold shrink-0 ${qaScoreToneClass(effectiveScore)}`}
        >
          {effectiveScore !== null ? `${effectiveScore} 分` : '待质检'}
        </span>
      </div>

      {/* 4-Domain Health Pills (2x2 clean grid inside 348px right inspector) */}
      <div className="grid grid-cols-2 gap-1.5">
        {FOUR_DOMAINS.map((dom) => {
          const val = effectiveDomains ? effectiveDomains[dom.key] : undefined;
          const s = typeof val === 'number' ? Math.round(val) : null;
          return (
            <div
              key={dom.key}
              data-testid={`inspector-qa-pill-${dom.key}`}
              title={dom.tip}
              className={`rounded-lg px-2 py-1.5 flex items-center justify-between gap-1 text-[11px] ${qaScoreToneClass(s)}`}
            >
              <span className="flex items-center gap-1.5 min-w-0">
                <span className={`w-2 h-2 rounded-full shrink-0 ${qaScoreDotClass(s)}`} />
                <span className="font-medium truncate">{dom.label}</span>
              </span>
              <span className="font-mono font-bold shrink-0">{s !== null ? s : '--'}</span>
            </div>
          );
        })}
      </div>

      {/* Summary / Defects List */}
      {effectiveSummary && (!unverified?.length || !measuredPassed) && (
        <div className="text-[11px] text-studio-secondary leading-relaxed bg-studio-panel/75 rounded-lg px-2.5 py-1.5 border border-studio-border">
          {effectiveSummary}
        </div>
      )}

      <QaReviewItems dimensions={unverified} passed={measuredPassed} />
      {effectiveDefects.length > 0 ? (
        <div data-testid="panel-qa-defects-list" className="space-y-1.5 max-h-36 overflow-y-auto studio-scroll">
          {effectiveDefects.map((def, idx) => (
            <div
              key={`${def.defect_type}-${idx}`}
              className="rounded-lg bg-studio-panel border border-studio-border p-2 space-y-0.5 text-[11px]"
            >
              <div className="flex items-center justify-between gap-1.5">
                <span className="font-semibold text-studio-text flex items-center gap-1 min-w-0 truncate">
                  <AlertTriangle className="w-3 h-3 text-amber-500 shrink-0" />
                  <span className="truncate">
                    {def.defect_type === 'internal_panel_split' ? '格内分屏割裂' : domainLabelZh(def.domain)}
                  </span>
                </span>
                <span
                  className={`px-1.5 py-0.5 rounded text-[9.5px] font-semibold shrink-0 ${
                    def.severity === 'high'
                      ? 'qa-pill-red'
                      : def.severity === 'medium'
                        ? 'qa-pill-amber'
                        : 'qa-pill-idle'
                  }`}
                >
                  {def.severity === 'high' ? '高优先' : def.severity === 'medium' ? '建议修' : '轻微'}
                </span>
              </div>
              <p className="text-studio-secondary leading-snug">{def.description}</p>
            </div>
          ))}
        </div>
      ) : effectiveScore !== null ? (
        unverified?.length && measuredPassed ? null :
        <div className="flex items-center gap-1.5 text-[12px] text-studio-secondary px-1">
          {measuredPassed && <CheckCircle2 className="w-3.5 h-3.5 shrink-0" />}
          <span>{measuredPassed ? '已测基础项通过' : '请结合原稿复核画面与故事细节'}</span>
        </div>
      ) : (
        <div className="text-[10.5px] text-studio-muted px-0.5">
          检查可测画质项，剧情动作、手部和服饰细节请结合原稿复核。
        </div>
      )}

      {/* Action Buttons */}
      <div className="grid grid-cols-2 gap-1.5 pt-0.5">
        <button
          type="button"
          data-testid="panel-qa-run-btn"
          disabled={anyBusy}
          onClick={onRunPanelQa}
          className="h-8 px-2 rounded-lg bg-studio-panel hover:bg-studio-hover border border-studio-border text-[11px] font-medium text-studio-text flex items-center justify-center gap-1 disabled:opacity-50 transition"
        >
          {busyPanelQa ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <ScanEye className="w-3.5 h-3.5 studio-accent-text" />}
          <span>检测当前格</span>
        </button>
        <button
          type="button"
          data-testid="inspector-page-qa-run-btn"
          disabled={anyBusy}
          onClick={onRunPageQa}
          className="h-8 px-2 rounded-lg studio-soft-indigo-btn text-[11px] font-semibold flex items-center justify-center gap-1 disabled:opacity-50 transition"
        >
          {busyPageQa ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <ShieldCheck className="w-3.5 h-3.5" />}
          <span>全页四维质检</span>
        </button>
      </div>

      <button
        type="button"
        data-testid="panel-qa-repair-btn"
        disabled={anyBusy}
        onClick={onRunAutoRepair}
        className={`w-full h-8 py-1.5 px-3 rounded-lg text-[11.5px] font-semibold flex items-center justify-center gap-1.5 disabled:opacity-50 active:scale-[0.98] transition ${
          effectiveScore !== null && effectiveScore >= 95 && effectiveDefects.length === 0
            ? 'studio-soft-indigo-btn'
            : 'bg-gradient-to-r from-indigo-600 to-violet-600 hover:from-indigo-500 hover:to-violet-500 text-white shadow-sm'
        }`}
      >
        {busyRepair ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Sparkles className="w-3.5 h-3.5" />}
        <span>
          {busyRepair
            ? 'AI 正在定向修复缺陷…'
            : effectiveScore !== null && effectiveScore >= 95 && effectiveDefects.length === 0
              ? '画质优异 · 可选 AI 二次精修（自动留档）'
              : 'AI 一键定向修复（自动留档可回滚）'}
        </span>
      </button>

      {(hasRepairComparison || rollbackVersion) && (
        <div className="grid grid-cols-2 gap-1.5">
          {hasRepairComparison && onOpenComparison && (
            <button
              type="button"
              data-testid="panel-qa-open-compare-btn"
              onClick={onOpenComparison}
              className="h-7 px-2 rounded-md studio-soft-indigo-btn text-[11px] font-medium flex items-center justify-center gap-1"
            >
              <Columns2 className="w-3 h-3" />
              <span>前后滑块对比</span>
            </button>
          )}
          {rollbackVersion && onQuickRollback && (
            <button
              type="button"
              data-testid="panel-qa-quick-rollback-btn"
              disabled={anyBusy}
              onClick={onQuickRollback}
              className={`h-7 px-2 rounded-md studio-danger-btn text-[11px] font-medium flex items-center justify-center gap-1 disabled:opacity-50 ${
                hasRepairComparison ? '' : 'col-span-2'
              }`}
            >
              <RotateCcw className="w-3 h-3" />
              <span>回滚至 v{rollbackVersion}</span>
            </button>
          )}
        </div>
      )}
    </div>
  );
};
