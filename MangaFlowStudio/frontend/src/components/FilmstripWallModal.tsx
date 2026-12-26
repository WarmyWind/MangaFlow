import { QaReviewItems } from './VisualQaPanel';
import React, { useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  ArrowRightCircle,
  BookOpen,
  CheckCircle2,
  Film,
  Image as ImageIcon,
  Loader2,
  ScanEye,
  ShieldCheck,
  Wrench,
  X,
} from 'lucide-react';
import { studioApi } from '../api/client';
import { LiquidTabs } from './LiquidTabs';
import { qaScoreToneClass } from './VisualQaPanel';
import type {
  PageAutoRepairResponse,
  ProjectDetail,
  ProjectVisualQaPageEntry,
  ProjectVisualQaReport,
} from '../types/studio';

interface FilmstripWallModalProps {
  open: boolean;
  project: ProjectDetail | null;
  currentPage: number;
  projectQaReport: ProjectVisualQaReport | null;
  onUpdateProjectQa: (report: ProjectVisualQaReport) => void;
  onJumpToPagePanel: (page: number, panelId?: string) => void;
  onPageRepaired?: (res: PageAutoRepairResponse) => Promise<void> | void;
  onOpenReader?: () => void;
  onClose: () => void;
  onToast: (msg: string, kind?: 'info' | 'success' | 'error') => void;
}

const PAGE_MOOD_ZH: Record<string, string> = {
  opening: '开篇建立',
  daily: '温馨日常',
  dialogue: '情绪对话',
  tension: '紧张对峙',
  climax: '高潮冲击',
  climax_action: '动作高潮',
  emotional: '情感催泪',
  psychological: '心理蒙太奇',
  time_bridge: '岁月过渡',
  finale: '终章高光',
  ending: '尾声收束',
  flashback: '回忆闪回',
};

// High-contrast dark-glass score badge so pills stay razor-sharp even over bright white comic corners!
function filmstripThumbScoreBadgeClass(score: number | null): string {
  if (score === null) {
    return 'bg-slate-950/90 text-slate-100 border border-white/30';
  }
  if (score >= 90) {
    return 'bg-slate-950/90 text-emerald-300 border border-emerald-400/65';
  }
  if (score >= 75) {
    return 'bg-slate-950/90 text-amber-300 border border-amber-400/70';
  }
  return 'bg-slate-950/90 text-rose-300 border border-rose-400/70';
}

function filmstripThumbScoreDotClass(score: number | null): string {
  if (score === null) return 'bg-slate-400';
  if (score >= 90) return 'bg-emerald-400';
  if (score >= 75) return 'bg-amber-400';
  return 'bg-rose-400';
}

export const FilmstripWallModal: React.FC<FilmstripWallModalProps> = ({
  open,
  project,
  currentPage,
  projectQaReport,
  onUpdateProjectQa,
  onJumpToPagePanel,
  onPageRepaired,
  onOpenReader,
  onClose,
  onToast,
}) => {
  const [filter, setFilter] = useState<'all' | 'flagged' | 'clean'>('all');
  const [busyAudit, setBusyAudit] = useState(false);
  const [repairingPage, setRepairingPage] = useState<number | null>(null);
  const [flaggedCursor, setFlaggedCursor] = useState(0);
  const [loadedThumbs, setLoadedThumbs] = useState<Record<string, boolean>>({});

  useEffect(() => {
    if (!open) return;
    setFilter('all');
    setFlaggedCursor(0);
  }, [open, project?.id]);

  // Build unified page list merging ProjectDetail pages + live ProjectVisualQaReport
  const mergedPages = useMemo(() => {
    if (!project) return [];
    const qaByPage = new Map<number, ProjectVisualQaPageEntry>();
    for (const qp of projectQaReport?.pages || []) {
      qaByPage.set(qp.page, qp);
    }
    return project.pages.map((pg) => {
      const qp = qaByPage.get(pg.page);
      const panelScores = pg.panels
        .map((p) => p.qa_score)
        .filter((s): s is number => typeof s === 'number');
      const fallbackScore =
        panelScores.length > 0
          ? Math.round(panelScores.reduce((a, b) => a + b, 0) / panelScores.length)
          : null;
      const score = qp ? qp.score : fallbackScore;
      const flaggedPanelIds = qp
        ? qp.flagged_panel_ids || []
        : pg.panels
            .filter((p) => (typeof p.qa_score === 'number' && p.qa_score < 85) || (p.qa_defects && p.qa_defects.length > 0))
            .map((p) => p.panel_id);
      const defectsCount = qp
        ? qp.defects_count
        : pg.panels.reduce((acc, p) => acc + (p.qa_defects?.length || 0), 0);

      return {
        page: pg.page,
        template_id: qp?.template_id || pg.template_id,
        page_mood: qp?.page_mood || '',
        summary: qp?.summary || pg.summary || '',
        panels_count: qp?.panels_count ?? pg.total_panels,
        rendered_count: qp?.rendered_count ?? pg.completed_panels,
        score,
        defects_count: defectsCount,
        flagged_panel_ids: flaggedPanelIds,
        image_url: qp?.page_image_url || pg.composed_url || pg.preview_url || '',
        has_flag: flaggedPanelIds.length > 0 || defectsCount > 0 || (typeof score === 'number' && score < 85),
      };
    });
  }, [project, projectQaReport]);

  const allFlaggedTargets = useMemo(() => {
    if (projectQaReport?.flagged_panels && projectQaReport.flagged_panels.length > 0) {
      return projectQaReport.flagged_panels.map((f) => ({ page: f.page, panelId: f.panel_id }));
    }
    const list: { page: number; panelId: string }[] = [];
    for (const pg of mergedPages) {
      for (const pid of pg.flagged_panel_ids) {
        list.push({ page: pg.page, panelId: pid });
      }
    }
    return list;
  }, [mergedPages, projectQaReport]);

  const visiblePages = useMemo(() => {
    if (filter === 'flagged') return mergedPages.filter((p) => p.has_flag);
    if (filter === 'clean') return mergedPages.filter((p) => !p.has_flag && typeof p.score === 'number');
    return mergedPages;
  }, [filter, mergedPages]);

  if (!open || !project) return null;

  const flaggedPagesCount = mergedPages.filter((p) => p.has_flag).length;
  const cleanPagesCount = mergedPages.filter((p) => !p.has_flag && typeof p.score === 'number').length;
  const overallScore =
    typeof projectQaReport?.average_score === 'number'
      ? Math.round(projectQaReport.average_score)
      : (() => {
          const valid = mergedPages.map((p) => p.score).filter((s): s is number => typeof s === 'number');
          return valid.length > 0 ? Math.round(valid.reduce((a, b) => a + b, 0) / valid.length) : null;
        })();

  const handleRunWholeBookQa = async () => {
    setBusyAudit(true);
    try {
      const rep = await studioApi.visualQaProject({ project_id: project.id, audit_scope: 'full' });
      onUpdateProjectQa(rep);
      onToast(
        `全书四维体检完成：共 ${rep.pages_audited} 页，均分 ${Math.round(rep.average_score)} 分（${rep.flagged_panels_count} 处待修分格）`,
        rep.flagged_panels_count === 0 ? 'success' : 'info',
      );
    } catch (e) {
      onToast(`全书体检失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
    } finally {
      setBusyAudit(false);
    }
  };

  const handleRepairWholePage = async (pageNum: number) => {
    setRepairingPage(pageNum);
    try {
      const res = await studioApi.visualQaPageRepair({
        project_id: project.id,
        page: pageNum,
        auto_rollback_on_regression: true,
      });
      await onPageRepaired?.(res);
      // Re-run whole-book QA snapshot so wall stays 100% live!
      try {
        const refreshed = await studioApi.visualQaProject({ project_id: project.id, audit_scope: 'full' });
        onUpdateProjectQa(refreshed);
      } catch {
        // non-fatal
      }
      onToast(
        res.summary ||
          `第 ${pageNum} 页批量修复完成（修复 ${res.repaired_count} 格${res.rolled_back_count ? `，回滚 ${res.rolled_back_count} 格` : ''}）`,
        'success',
      );
    } catch (e) {
      onToast(`第 ${pageNum} 页批量修复失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
    } finally {
      setRepairingPage(null);
    }
  };

  const handleJumpNextFlagged = () => {
    if (allFlaggedTargets.length === 0) {
      onToast('全书暂无待修复分格，画质状态良好！', 'success');
      return;
    }
    const target = allFlaggedTargets[flaggedCursor % allFlaggedTargets.length];
    setFlaggedCursor((c) => c + 1);
    onJumpToPagePanel(target.page, target.panelId);
    onClose();
  };

  return (
    <div
      data-testid="filmstrip-wall-modal"
      className="fixed inset-0 z-50 flex items-center justify-center p-3 lg:p-5 spatial-modal-backdrop"
      onClick={onClose}
    >
      <div
        className="w-full max-w-[1360px] h-[90vh] rounded-2xl border border-studio-borderStrong flex flex-col overflow-hidden spatial-modal-sheet"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Top Header */}
        <div className="px-5 py-3 border-b border-studio-border flex items-center justify-between gap-3 shrink-0">
          <div className="flex items-center gap-2.5 min-w-0">
            <div className="w-8 h-8 rounded-xl studio-badge-indigo flex items-center justify-center shrink-0">
              <Film className="w-4 h-4" />
            </div>
            <div className="min-w-0">
              <div className="flex items-center gap-2">
                <h2 className="text-sm font-semibold text-studio-text truncate">
                  全书分镜墙 · {project.title}
                </h2>
                <span className="px-2 py-0.5 rounded-full studio-badge-neutral text-[10.5px] font-mono shrink-0">
                  共 {project.pages.length} 页
                </span>
                <span
                  data-testid="filmstrip-overall-score"
                  className={`px-2 py-0.5 rounded-full text-[10.5px] font-mono font-bold shrink-0 ${qaScoreToneClass(overallScore)}`}
                >
                  {overallScore !== null ? `全书均分 ${overallScore}` : '尚未全书体检'}
                </span>
              </div>
              <p className="text-[11px] text-studio-muted truncate mt-0.5">
                {projectQaReport?.summary || '全局鸟瞰每一页分镜节奏与四维画质健康分，点击任意页或待修分格直达画布精修（快捷键 G）'}
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            {onOpenReader && project.pages.length > 0 && (
              <button
                type="button"
                data-testid="filmstrip-open-reader-btn"
                onClick={() => {
                  onClose();
                  onOpenReader();
                }}
                className="h-8 px-3 rounded-lg bg-studio-surface hover:bg-studio-hover border border-studio-border text-xs font-medium text-studio-text flex items-center gap-1.5 whitespace-nowrap transition"
              >
                <BookOpen className="w-3.5 h-3.5 studio-accent-text" />
                <span>沉浸阅读 (V)</span>
              </button>
            )}

            <button
              type="button"
              data-testid="filmstrip-run-project-qa-btn"
              disabled={busyAudit || repairingPage !== null || project.pages.length === 0}
              onClick={() => void handleRunWholeBookQa()}
              className="h-8 px-3 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-semibold flex items-center gap-1.5 shadow-sm disabled:opacity-50 whitespace-nowrap"
            >
              {busyAudit ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <ScanEye className="w-3.5 h-3.5" />}
              <span>{busyAudit ? '正在全书体检…' : '全书四维体检'}</span>
            </button>

            <button
              type="button"
              data-testid="filmstrip-jump-next-flagged-btn"
              disabled={allFlaggedTargets.length === 0}
              onClick={handleJumpNextFlagged}
              className="h-8 px-3 rounded-lg studio-soft-amber-btn text-xs font-semibold flex items-center gap-1.5 disabled:opacity-45 whitespace-nowrap"
            >
              <ArrowRightCircle className="w-3.5 h-3.5" />
              <span>跳转下一处待修 ({allFlaggedTargets.length})</span>
            </button>

            <button
              type="button"
              data-testid="filmstrip-close-btn"
              onClick={onClose}
              title="关闭 (Esc)"
              className="w-8 h-8 rounded-lg hover:bg-studio-surface flex items-center justify-center text-studio-muted hover:text-studio-text shrink-0"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>

        {!!projectQaReport?.unverified_dimensions?.length && (
          <div className="px-5 py-2 border-b border-studio-border">
            <QaReviewItems dimensions={projectQaReport.unverified_dimensions} passed={projectQaReport.passed} />
          </div>
        )}

        {/* Filter Sub-bar */}
        <div className="px-5 py-2 border-b border-studio-border bg-studio-surface/40 flex items-center justify-between gap-2 flex-wrap shrink-0">
          <LiquidTabs<'all' | 'flagged' | 'clean'>
            value={filter}
            onChange={setFilter}
            className="rounded-full"
            buttonClassName="h-7 px-3 rounded-full text-[11.5px] font-medium"
            pillClassName="bg-indigo-600 rounded-full shadow-sm"
            options={[
              { id: 'all', testId: 'filmstrip-filter-all', label: `全部页面 (${mergedPages.length})` },
              { id: 'flagged', testId: 'filmstrip-filter-flagged', label: `待修页面 (${flaggedPagesCount})` },
              { id: 'clean', testId: 'filmstrip-filter-clean', label: `已达标 (${cleanPagesCount})` },
            ]}
          />
          <div className="text-[11px] text-studio-muted flex items-center gap-2">
            <span className="inline-flex items-center gap-1">
              <span className="w-2 h-2 rounded-full bg-emerald-500" /> 90+ 优秀
            </span>
            <span className="inline-flex items-center gap-1">
              <span className="w-2 h-2 rounded-full bg-amber-500" /> 75-89 建议优化
            </span>
            <span className="inline-flex items-center gap-1">
              <span className="w-2 h-2 rounded-full bg-rose-500" /> &lt;75 需修复
            </span>
          </div>
        </div>

        {/* Responsive Multi-Page Storyboard Grid */}
        <div className="flex-1 min-h-0 overflow-y-auto studio-scroll p-4 lg:p-5">
          {visiblePages.length === 0 ? (
            <div className="py-16 text-center space-y-2 text-xs text-studio-muted">
              <CheckCircle2 className="w-8 h-8 mx-auto text-emerald-500 opacity-80" />
              <div className="font-semibold text-studio-text">当前筛选条件下无匹配页面</div>
              {filter !== 'all' && (
                <button
                  type="button"
                  onClick={() => setFilter('all')}
                  className="h-7 px-3 rounded-lg studio-soft-indigo-btn text-xs font-medium mt-1"
                >
                  查看全部页面
                </button>
              )}
            </div>
          ) : (
            <div
              className={`grid gap-4 p-1.5 ${
                visiblePages.length <= 4
                  ? 'max-w-5xl mx-auto grid-cols-2 sm:grid-cols-4'
                  : visiblePages.length <= 8
                    ? 'grid-cols-2 sm:grid-cols-3 lg:grid-cols-4'
                    : 'grid-cols-2 sm:grid-cols-3 lg:grid-cols-4 xl:grid-cols-5'
              }`}
            >
              {visiblePages.map((pg) => {
                const isCurrent = pg.page === currentPage;
                const isRepairing = repairingPage === pg.page;
                return (
                  <div
                    key={pg.page}
                    data-testid={`filmstrip-page-card-${pg.page}`}
                    data-glow-card=""
                    data-tilt-card=""
                    className={`relative rounded-xl border bg-studio-surface overflow-hidden flex flex-col ${
                      isCurrent
                        ? 'border-indigo-500 ring-2 ring-indigo-500/35 shadow-lg shadow-indigo-500/15'
                        : pg.has_flag
                          ? 'border-amber-500/45 hover:border-amber-400'
                          : 'border-studio-border hover:border-studio-borderStrong'
                    }`}
                  >
                    <div aria-hidden="true" className="tilt-foil" />
                    {/* Clickable Thumbnail (eager load up to 32 pages + dark shimmer skeleton until onLoad!) */}
                    <button
                      type="button"
                      onClick={() => {
                        onJumpToPagePanel(pg.page);
                        onClose();
                      }}
                      className="relative aspect-[210/297] w-full bg-studio-app overflow-hidden group text-left"
                      title={`点击跳转到第 ${pg.page} 页画布`}
                    >
                      {pg.image_url ? (
                        <>
                          {!loadedThumbs[pg.image_url] && (
                            <div
                              aria-hidden="true"
                              className="absolute inset-0 bg-gradient-to-br from-slate-800/85 via-slate-900/95 to-slate-800/85 animate-pulse flex items-center justify-center"
                            >
                              <span className="text-[10px] font-mono text-slate-400">P{pg.page}</span>
                            </div>
                          )}
                          <img
                            src={pg.image_url}
                            alt={`P${pg.page}`}
                            loading={project.pages.length <= 32 ? 'eager' : 'lazy'}
                            onLoad={() =>
                              setLoadedThumbs((prev) =>
                                prev[pg.image_url] ? prev : { ...prev, [pg.image_url]: true },
                              )
                            }
                            onError={() =>
                              setLoadedThumbs((prev) =>
                                prev[pg.image_url] ? prev : { ...prev, [pg.image_url]: true },
                              )
                            }
                            className={`w-full h-full object-contain bg-white group-hover:scale-[1.02] transition-all duration-200 ${
                              loadedThumbs[pg.image_url] ? 'opacity-100' : 'opacity-0'
                            }`}
                          />
                        </>
                      ) : (
                        <div className="w-full h-full bg-studio-app flex flex-col items-center justify-center gap-1 text-studio-muted">
                          <ImageIcon className="w-6 h-6 opacity-40" />
                          <span className="text-[10.5px]">P{pg.page} 未合成</span>
                        </div>
                      )}

                      {/* Top Badges */}
                      <span className="absolute top-1.5 left-1.5 px-1.5 py-0.5 rounded bg-slate-950/80 text-white text-[10px] font-mono font-bold backdrop-blur-sm border border-white/15">
                        P{pg.page}
                      </span>
                      <span
                        data-testid={`filmstrip-page-score-${pg.page}`}
                        className={`absolute top-1.5 right-1.5 px-2 py-0.5 rounded-full text-[10px] font-mono font-bold shadow-[0_2px_8px_rgba(0,0,0,0.45)] backdrop-blur-md inline-flex items-center gap-1 ${filmstripThumbScoreBadgeClass(pg.score)}`}
                      >
                        <span className={`w-1.5 h-1.5 rounded-full shrink-0 ${filmstripThumbScoreDotClass(pg.score)}`} />
                        <span>{pg.score !== null ? `${Math.round(pg.score)}分` : '待检'}</span>
                      </span>

                      {pg.page_mood && (
                        <span className="absolute bottom-1.5 left-1.5 px-1.5 py-0.5 rounded bg-black/70 text-white text-[9.5px] font-medium backdrop-blur-sm">
                          {PAGE_MOOD_ZH[pg.page_mood] || pg.page_mood}
                        </span>
                      )}
                    </button>

                    {/* Footer Meta & Actions */}
                    <div className="p-2 space-y-1.5 flex-1 flex flex-col">
                      <div className="flex items-center justify-between gap-1 text-[10.5px]">
                        <span className="font-mono text-studio-muted">
                          {pg.rendered_count}/{pg.panels_count} 格
                        </span>
                        {pg.defects_count > 0 ? (
                          <span className="studio-amber-text font-semibold flex items-center gap-0.5">
                            <AlertTriangle className="w-3 h-3" />
                            <span>{pg.defects_count} 处待修</span>
                          </span>
                        ) : pg.score !== null ? (
                          <span className="studio-emerald-text font-medium flex items-center gap-0.5">
                            <ShieldCheck className="w-3 h-3" />
                            <span>无待修项</span>
                          </span>
                        ) : null}
                      </div>

                      {pg.summary && (
                        <p className="text-[10.5px] text-studio-secondary line-clamp-2 leading-snug">
                          {pg.summary}
                        </p>
                      )}

                      {pg.flagged_panel_ids.length > 0 && (
                        <div className="flex flex-wrap gap-1">
                          {pg.flagged_panel_ids.slice(0, 3).map((pid) => (
                            <button
                              key={pid}
                              type="button"
                              onClick={() => {
                                onJumpToPagePanel(pg.page, pid);
                                onClose();
                              }}
                              className="px-1.5 py-0.5 rounded studio-badge-amber text-[9.5px] font-mono hover:opacity-85 transition"
                              title={`直达第 ${pg.page} 页分格 ${pid}`}
                            >
                              {pid}
                            </button>
                          ))}
                        </div>
                      )}

                      {pg.has_flag && (
                        <button
                          type="button"
                          data-testid={`filmstrip-page-repair-${pg.page}`}
                          disabled={repairingPage !== null || busyAudit}
                          onClick={() => void handleRepairWholePage(pg.page)}
                          className="mt-auto w-full h-7 px-2 rounded-lg bg-amber-600 hover:bg-amber-500 text-white text-[10.5px] font-semibold flex items-center justify-center gap-1 shadow-sm disabled:opacity-50 transition"
                        >
                          {isRepairing ? (
                            <Loader2 className="w-3 h-3 animate-spin" />
                          ) : (
                            <Wrench className="w-3 h-3" />
                          )}
                          <span>{isRepairing ? '修复中…' : '本页一键全部修复'}</span>
                        </button>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
