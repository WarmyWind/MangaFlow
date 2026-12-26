import React, { useEffect, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  Contrast,
  Download,
  ExternalLink,
  FileArchive,
  FileCheck2,
  FileCode2,
  Image as ImageIcon,
  Layers,
  Loader2,
  Paintbrush,
  Play,
  RefreshCw,
  RotateCcw,
  ScanEye,
  ShieldCheck,
  Smartphone,
  Sparkles,
  Type,
  Wrench,
  XCircle,
} from 'lucide-react';
import { studioApi } from '../../api/client';
import { DomainHealthPills, QaReviewItems, qaScoreToneClass } from '../VisualQaPanel';
import { formatProviderLabel } from '../../utils/formatters';
import {
  ensureFontSpecLoaded,
  findMatchingStudioFont,
  groupStudioFonts,
  resolveCanvasFontFamily,
} from '../../utils/studioFonts';
import type {
  BackendCapabilities,
  InpaintTarget,
  PageVisualQaReport,
  PipelinePanelSnapshot,
  PipelineQaReport,
  PipelineStatusPayload,
  PipelineStepId,
  ProjectLetteringFonts,
  StudioFontItem,
  StudioMode,
  VisualQaRepairComparison,
} from '../../types/studio';

const PANEL_ROLE_ZH: Record<string, string> = {
  establishing: '远景建立镜头',
  full: '全身镜头',
  medium: '中景对话镜头',
  closeup: '情绪特写镜头',
  impact: '冲击高潮镜头',
  insert: '细节插入镜头',
  scenery: '静默空镜镜头',
  cover: '扉页封面镜头',
};

// ============================================================================
// STEP 5: 逐格绘制与精修 (Per-Page/Panel Render + 4-Domain Visual QA + Auto-Repair)
// ============================================================================

interface StepPanelsStudioProps {
  status: PipelineStatusPayload;
  studioMode: StudioMode;
  onRefresh: () => Promise<void>;
  onJobStarted: (jobId: string) => void;
  onOpenProgress: () => void;
  onOpenInpaintTarget: (t: InpaintTarget) => void;
  onOpenPanelInCanvas: (page: number, panelId: string) => void;
  onShowRepairComparison?: (cmp: VisualQaRepairComparison) => void;
  onNextStep: () => void;
  onToast: (msg: string, kind?: 'info' | 'success' | 'error') => void;
}

export const StepPanelsStudio: React.FC<StepPanelsStudioProps> = ({
  status,
  studioMode,
  onRefresh,
  onJobStarted,
  onOpenProgress,
  onOpenInpaintTarget,
  onOpenPanelInCanvas,
  onShowRepairComparison,
  onNextStep,
  onToast,
}) => {
  const isEasy = studioMode === 'easy';
  const [pageFilter, setPageFilter] = useState<number | 'all'>('all');
  const [autoVisualQa, setAutoVisualQa] = useState<boolean>(true);
  const [busyKey, setBusyKey] = useState<string>('');
  const [pageQaSummary, setPageQaSummary] = useState<Record<number, PageVisualQaReport>>({});

  const handleBatchRender = async (scope: 'pending' | 'pages', pages?: number[]) => {
    setBusyKey(`batch:${scope}`);
    try {
      const job = await studioApi.pipelineRenderPanels(status.project_id, {
        scope,
        pages,
        auto_visual_qa: autoVisualQa,
      });
      onJobStarted(job.id);
      onToast(
        scope === 'pending'
          ? `已启动全部待完成分格绘制任务${autoVisualQa ? '（已开启四维自动质检）' : ''}`
          : `已启动第 ${pages?.join(',')} 页绘制任务`,
        'success',
      );
    } catch (e) {
      onToast(`启动绘制失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
    } finally {
      setBusyKey('');
    }
  };

  const handleRunPageVisualQa = async (targetPageNum: number) => {
    setBusyKey(`qa:page:${targetPageNum}`);
    try {
      const rep = await studioApi.visualQaPage({
        project_id: status.project_id,
        page: targetPageNum,
      });
      setPageQaSummary((prev) => ({ ...prev, [targetPageNum]: rep }));
      await onRefresh();
      onToast(
        `第 ${targetPageNum} 页四维质检完成：均分 ${Math.round(rep.score ?? rep.average_score)} 分（${rep.total_defects} 项待修）`,
        rep.passed ? 'success' : 'info',
      );
    } catch (e) {
      onToast(`全页四维质检失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
    } finally {
      setBusyKey('');
    }
  };

  const handleRepairPanel = async (pnl: PipelinePanelSnapshot) => {
    setBusyKey(`repair:${pnl.id}`);
    try {
      const res = await studioApi.visualQaRepair({
        project_id: status.project_id,
        panel_id: pnl.id,
      });
      await onRefresh();
      if (res.before_image_url && (res.after_image_url || res.image_url) && onShowRepairComparison) {
        onShowRepairComparison({
          panelId: pnl.id,
          label: `P${pnl.page} 分格 ${pnl.id}`,
          beforeImageUrl: res.before_image_url,
          afterImageUrl: res.after_image_url || res.image_url || pnl.image_url,
          beforeScore: res.score_before,
          afterScore: res.score_after,
          rollbackVersion: res.before_version ?? null,
          summary:
            res.status === 'clean'
              ? '已测基础项无需修复，建议结合原稿抽检。'
              : res.rolled_back
                ? '修复后得分未提升，系统已自动回滚至原图。'
                : `AI 定向修复完成：质检评分 ${Math.round(res.score_before)} → ${Math.round(res.score_after)} 分`,
          repairedDefects: (res.defects_before || []).map((d) => d.description).slice(0, 4),
        });
      }
      onToast(
        res.status === 'clean'
          ? `分格 ${pnl.id} 已测基础项无需修复`
          : res.rolled_back
            ? `分格 ${pnl.id} 修复未优于原图，已自动安全回滚`
            : `分格 ${pnl.id} AI 定向修复完成（${Math.round(res.score_before)} → ${Math.round(res.score_after)} 分）`,
        res.rolled_back ? 'info' : 'success',
      );
    } catch (e) {
      onToast(`AI 定向修复失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
    } finally {
      setBusyKey('');
    }
  };

  const handleSingleRender = async (pnl: PipelinePanelSnapshot) => {
    setBusyKey(`render:${pnl.id}`);
    try {
      const res = await studioApi.generatePanel({
        ...pnl.generation_params,
        project_id: status.project_id,
        panel_id: pnl.id,
        mode: 't2i',
      });
      await onRefresh();
      onToast(`分格 ${pnl.id} 绘制完成 (seed=${res.seed})`, 'success');
    } catch (e) {
      onToast(`绘制失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
    } finally {
      setBusyKey('');
    }
  };

  const handleRollbackPrev = async (pnl: PipelinePanelSnapshot) => {
    const vers = pnl.generation_params.versions || [];
    if (vers.length < 2) return;
    const curVer = pnl.active_version ?? vers[vers.length - 1].version;
    const prev = [...vers].reverse().find((v) => v.version < curVer) || vers[0];
    setBusyKey(`rb:${pnl.id}`);
    try {
      await studioApi.rollbackPanel(status.project_id, pnl.id, prev.version);
      await onRefresh();
      onToast(`已将分格 ${pnl.id} 回滚到 v${prev.version}`, 'success');
    } catch (e) {
      onToast(`回滚失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
    } finally {
      setBusyKey('');
    }
  };

  const visiblePanels = status.pages
    .filter((pg) => pageFilter === 'all' || pg.page === pageFilter)
    .flatMap((pg) => pg.panels);

  return (
    <div data-testid="pipeline-step-panels" className="space-y-4">
      {/* Top Action Bar */}
      <div className="rounded-xl bg-studio-panel border border-studio-border p-3 flex items-center justify-between gap-2 flex-wrap">
        <div className="flex items-center gap-2 flex-wrap">
          <button
            type="button"
            data-testid="pipeline-panels-render-pending-btn"
            disabled={Boolean(busyKey) || status.pages.length === 0}
            onClick={() => void handleBatchRender('pending')}
            className="h-8 px-3 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-medium flex items-center gap-1.5 shadow-sm disabled:opacity-50"
          >
            {busyKey === 'batch:pending' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
            <span>绘制全部待完成格</span>
          </button>

          {pageFilter !== 'all' && (
            <button
              type="button"
              disabled={Boolean(busyKey)}
              onClick={() => void handleBatchRender('pages', [pageFilter])}
              className="h-8 px-2.5 rounded-lg studio-soft-indigo-btn text-xs font-medium flex items-center gap-1"
            >
              <RefreshCw className="w-3.5 h-3.5" />
              <span>重绘第 {pageFilter} 页全部格</span>
            </button>
          )}

          <button
            type="button"
            data-testid="pipeline-panels-qa-page-btn"
            disabled={Boolean(busyKey) || status.pages.length === 0}
            onClick={() =>
              void handleRunPageVisualQa(
                pageFilter === 'all' ? status.pages[0]?.page || 1 : pageFilter,
              )
            }
            className="h-8 px-2.5 rounded-lg studio-soft-indigo-btn text-xs font-semibold flex items-center gap-1.5 disabled:opacity-50"
          >
            {busyKey.startsWith('qa:page:') ? (
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
            ) : (
              <ScanEye className="w-3.5 h-3.5" />
            )}
            <span>
              全页四维质检 (P{pageFilter === 'all' ? status.pages[0]?.page || 1 : pageFilter})
            </span>
          </button>

          <label className="h-8 px-2.5 rounded-lg bg-studio-surface border border-studio-border text-xs text-studio-secondary flex items-center gap-1.5 cursor-pointer select-none">
            <input
              type="checkbox"
              data-testid="pipeline-panels-auto-qa-toggle"
              checked={autoVisualQa}
              onChange={(e) => setAutoVisualQa(e.target.checked)}
              className="accent-indigo-500 rounded"
            />
            <span>出图后自动四维质检</span>
          </label>

          <button
            type="button"
            onClick={onOpenProgress}
            className="h-8 px-2.5 rounded-lg bg-studio-surface hover:bg-studio-hover border border-studio-border text-xs font-medium text-studio-secondary hover:text-studio-text flex items-center gap-1.5"
          >
            <Activity className="w-3.5 h-3.5" />
            <span>实时进度</span>
          </button>
        </div>

        <button
          type="button"
          onClick={onNextStep}
          className="h-8 px-3 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium flex items-center gap-1"
        >
          <span>{isEasy ? '进入气泡与多格式发布' : '进入嵌字与网点'}</span>
          <ArrowRight className="w-3.5 h-3.5" />
        </button>
      </div>

      {/* Live Page QA Summary Banner when inspected */}
      {(() => {
        const activePg = pageFilter === 'all' ? status.pages[0]?.page : pageFilter;
        const rep = activePg ? pageQaSummary[activePg] : undefined;
        if (!rep) return null;
        return (
          <div
            data-testid="step5-page-qa-summary"
            className="rounded-xl bg-studio-panel border border-studio-border p-3 flex items-center justify-between gap-3 flex-wrap"
          >
            <div className="flex items-center gap-2 min-w-0">
              <span className={`px-2 py-0.5 rounded-full text-xs font-mono font-bold ${qaScoreToneClass(rep.score)}`}>
                P{rep.page} 四维均分 {Math.round(rep.score ?? rep.average_score)}
              </span>
              <span className="text-xs text-studio-secondary truncate">{rep.summary}</span>
            </div>
            <div className="w-full sm:w-auto sm:min-w-[340px]">
              <DomainHealthPills domainScores={rep.domain_scores} compact />
            </div>
            <QaReviewItems dimensions={rep.unverified_dimensions} passed={rep.passed} />
          </div>
        );
      })()}

      {/* Page Filter Pills */}
      {status.pages.length > 1 && (
        <div className="flex items-center gap-1.5 flex-wrap">
          <button
            type="button"
            onClick={() => setPageFilter('all')}
            className={`h-7 px-3 rounded-full text-xs font-medium ${
              pageFilter === 'all'
                ? 'bg-indigo-600 text-white'
                : 'bg-studio-panel border border-studio-border text-studio-secondary'
            }`}
          >
            全部页
          </button>
          {status.pages.map((pg) => (
            <button
              key={pg.page}
              type="button"
              onClick={() => setPageFilter(pg.page)}
              className={`h-7 px-3 rounded-full text-xs font-medium ${
                pageFilter === pg.page
                  ? 'bg-indigo-600 text-white'
                  : 'bg-studio-panel border border-studio-border text-studio-secondary'
              }`}
            >
              第 {pg.page} 页 ({pg.completed_panels}/{pg.total_panels})
            </button>
          ))}
        </div>
      )}

      {/* Commercial Panel Card Gallery */}
      {visiblePanels.length === 0 ? (
        <div className="rounded-xl bg-studio-panel border border-dashed border-studio-borderStrong p-10 text-center text-xs text-studio-muted">
          尚未规划分格，请先返回步骤 3 规划分镜。
        </div>
      ) : (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-3.5">
          {visiblePanels.map((pnl) => {
            const done = pnl.status === 'generated' && Boolean(pnl.image_url);
            const gp = pnl.generation_params;
            return (
              <div
                key={pnl.id}
                className="rounded-xl bg-studio-panel border border-studio-border overflow-hidden flex flex-col"
              >
                <div className="aspect-[4/3] bg-studio-app relative flex items-center justify-center overflow-hidden">
                  {pnl.image_url ? (
                    <img src={pnl.image_url} alt={pnl.id} className="w-full h-full object-cover" />
                  ) : (
                    <div className="flex flex-col items-center gap-1.5 text-studio-muted">
                      <ImageIcon className="w-7 h-7 opacity-40" />
                      <span className="text-[11px]">待绘制 ({pnl.id})</span>
                    </div>
                  )}
                  <span
                    className={`absolute top-2 left-2 px-2 py-0.5 rounded-md text-[10px] font-mono font-semibold backdrop-blur-sm shadow-sm ${
                      done
                        ? 'bg-slate-950/80 text-emerald-300 border border-emerald-400/35'
                        : 'bg-slate-950/80 text-amber-300 border border-amber-400/35'
                    }`}
                  >
                    P{pnl.page} · {pnl.id}
                  </span>
                  {pnl.versions_count > 0 && (
                    <span className="absolute top-2 right-2 px-1.5 py-0.5 rounded-md bg-slate-950/80 backdrop-blur-sm text-white text-[10px] font-mono border border-white/15 shadow-sm">
                      v{pnl.active_version || pnl.versions_count}/{pnl.versions_count}
                    </span>
                  )}
                </div>

                <div className="p-3 space-y-2 flex-1 flex flex-col">
                  <div className="flex items-start justify-between gap-1.5">
                    <div className="text-[11px] text-studio-secondary line-clamp-2 min-h-[30px] flex-1">
                      {pnl.beat_summary || PANEL_ROLE_ZH[pnl.role] || `${pnl.role}镜头`}
                    </div>
                    {typeof gp.qa_score === 'number' && (
                      <span
                        data-testid={`step5-panel-qa-score-${pnl.id}`}
                        className={`px-1.5 py-0.5 rounded-full text-[10px] font-mono font-bold shrink-0 ${qaScoreToneClass(gp.qa_score)}`}
                      >
                        {Math.round(gp.qa_score)}分
                      </span>
                    )}
                  </div>
                  {gp.qa_domain_scores && (
                    <DomainHealthPills
                      domainScores={gp.qa_domain_scores}
                      compact
                      testIdPrefix={`step5-qa-${pnl.id}`}
                    />
                  )}
                  {!isEasy && (
                    <div className="text-[10px] font-mono text-studio-muted truncate">
                      {formatProviderLabel(gp.provider)} · seed={gp.seed} · {gp.width}×{gp.height}
                    </div>
                  )}

                  {/* Direct Actions */}
                  <div className="mt-auto pt-1 grid grid-cols-2 gap-1.5">
                    <button
                      type="button"
                      disabled={Boolean(busyKey)}
                      onClick={() => void handleSingleRender(pnl)}
                      className="h-7 px-2 rounded-md bg-indigo-600 hover:bg-indigo-500 text-white text-[11px] font-medium flex items-center justify-center gap-1 disabled:opacity-50"
                    >
                      {busyKey === `render:${pnl.id}` ? (
                        <Loader2 className="w-3 h-3 animate-spin" />
                      ) : (
                        <Sparkles className="w-3 h-3" />
                      )}
                      <span>{done ? '重绘' : '绘制'}</span>
                    </button>
                    <button
                      type="button"
                      data-testid={`step5-panel-repair-${pnl.id}`}
                      disabled={!done || Boolean(busyKey)}
                      onClick={() => void handleRepairPanel(pnl)}
                      className="h-7 px-2 rounded-md studio-soft-amber-btn text-[11px] font-semibold flex items-center justify-center gap-1 disabled:opacity-40"
                    >
                      {busyKey === `repair:${pnl.id}` ? (
                        <Loader2 className="w-3 h-3 animate-spin" />
                      ) : (
                        <Wrench className="w-3 h-3" />
                      )}
                      <span>AI 质检修复</span>
                    </button>
                    <button
                      type="button"
                      disabled={!done}
                      onClick={() =>
                        onOpenInpaintTarget({
                          kind: 'panel',
                          projectId: status.project_id,
                          targetId: pnl.id,
                          label: `P${pnl.page} 分格 ${pnl.id}`,
                          imageUrl: pnl.image_url,
                          initialParams: pnl.generation_params,
                        })
                      }
                      className="h-7 px-2 rounded-md studio-soft-indigo-btn text-[11px] font-medium flex items-center justify-center gap-1 disabled:opacity-40"
                    >
                      <Paintbrush className="w-3 h-3" />
                      <span>涂抹精修</span>
                    </button>
                    {pnl.versions_count >= 2 ? (
                      <button
                        type="button"
                        disabled={Boolean(busyKey)}
                        onClick={() => void handleRollbackPrev(pnl)}
                        className="h-7 px-2 rounded-md bg-studio-surface hover:bg-studio-hover border border-studio-border text-[11px] text-studio-secondary hover:text-studio-text flex items-center justify-center gap-1 disabled:opacity-35"
                      >
                        <RotateCcw className="w-3 h-3" />
                        <span>回滚上版</span>
                      </button>
                    ) : (
                      <button
                        type="button"
                        onClick={() => onOpenPanelInCanvas(pnl.page, pnl.id)}
                        className="h-7 px-2 rounded-md bg-studio-surface hover:bg-studio-hover border border-studio-border text-[11px] text-studio-secondary hover:text-studio-text flex items-center justify-center gap-1"
                      >
                        <Layers className="w-3 h-3" />
                        <span>画布精修</span>
                      </button>
                    )}
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
};

// ============================================================================
// STEP 6: 嵌字排版与网点后处理 (Re-letter, Screentone, Ink Normalize)
// ============================================================================

interface StepPostprocessStudioProps {
  status: PipelineStatusPayload;
  backends?: BackendCapabilities | null;
  fonts?: StudioFontItem[];
  defaultFonts?: { speech_font: string; narration_font: string; sfx_font: string };
  onRefresh: () => Promise<void>;
  onSwitchToCanvasPage: (page: number) => void;
  onNextStep: () => void;
  onToast: (msg: string, kind?: 'info' | 'success' | 'error') => void;
}

export const StepPostprocessStudio: React.FC<StepPostprocessStudioProps> = ({
  status,
  backends,
  fonts = [],
  defaultFonts,
  onRefresh,
  onSwitchToCanvasPage,
  onNextStep,
  onToast,
}) => {
  const [lpi, setLpi] = useState<number>(65);
  const [contrast, setContrast] = useState<number>(1.15);
  const [bgDenoise, setBgDenoise] = useState<number>(
    typeof status.generation_defaults?.bg_dedetail_denoise === 'number'
      ? status.generation_defaults.bg_dedetail_denoise
      : 0.68,
  );
  const [bgTweakerStrength, setBgTweakerStrength] = useState<number>(
    typeof status.generation_defaults?.bg_dedetail_tweaker_strength === 'number'
      ? status.generation_defaults.bg_dedetail_tweaker_strength
      : -0.95,
  );
  const [bgStyleStrength, setBgStyleStrength] = useState<number>(
    typeof status.generation_defaults?.bg_dedetail_style_strength === 'number'
      ? status.generation_defaults.bg_dedetail_style_strength
      : 0.5,
  );
  const [selectedPages, setSelectedPages] = useState<number[]>([]);
  const [busyAction, setBusyAction] = useState<string>('');
  const [speechFont, setSpeechFont] = useState<string>('chill_round');
  const [narrationFont, setNarrationFont] = useState<string>('lxgw_wenkai');

  const fontGroups = groupStudioFonts(fonts);

  useEffect(() => {
    if (typeof status.generation_defaults?.bg_dedetail_denoise === 'number') {
      setBgDenoise(status.generation_defaults.bg_dedetail_denoise);
    }
    if (typeof status.generation_defaults?.bg_dedetail_tweaker_strength === 'number') {
      setBgTweakerStrength(status.generation_defaults.bg_dedetail_tweaker_strength);
    }
    if (typeof status.generation_defaults?.bg_dedetail_style_strength === 'number') {
      setBgStyleStrength(status.generation_defaults.bg_dedetail_style_strength);
    }
  }, [
    status.project_id,
    status.generation_defaults?.bg_dedetail_denoise,
    status.generation_defaults?.bg_dedetail_tweaker_strength,
    status.generation_defaults?.bg_dedetail_style_strength,
  ]);

  useEffect(() => {
    const savedLf = (status.postprocess_meta?.lettering_fonts || {}) as ProjectLetteringFonts;
    const spSpec = savedLf.speech_font || defaultFonts?.speech_font || 'chill_round';
    const nrSpec = savedLf.narration_font || defaultFonts?.narration_font || 'lxgw_wenkai';
    setSpeechFont(findMatchingStudioFont(spSpec, fonts)?.id || spSpec);
    setNarrationFont(findMatchingStudioFont(nrSpec, fonts)?.id || nrSpec);
  }, [status.project_id, status.postprocess_meta?.lettering_fonts, defaultFonts, fonts]);

  const handleApplyFonts = async () => {
    setBusyAction('apply_fonts');
    try {
      await Promise.all([
        ensureFontSpecLoaded(speechFont, fonts),
        ensureFontSpecLoaded(narrationFont, fonts),
      ]);
      if (selectedPages.length > 0 && selectedPages.length < status.pages.length) {
        let totalBubbles = 0;
        for (const pgNum of selectedPages) {
          const res = await studioApi.applyLetteringFont(status.project_id, {
            speech_font: speechFont,
            narration_font: narrationFont,
            scope: 'page',
            page: pgNum,
            recompose: true,
          });
          totalBubbles += res.updated_bubbles;
        }
        await onRefresh();
        onToast(`已为第 ${selectedPages.join(', ')} 页更换字体并重绘（更新 ${totalBubbles} 个气泡）`, 'success');
      } else {
        const res = await studioApi.applyLetteringFont(status.project_id, {
          speech_font: speechFont,
          narration_font: narrationFont,
          scope: 'project',
          recompose: true,
        });
        await onRefresh();
        onToast(
          `全项目字体已切换并重绘 ${res.affected_pages.length} 页（更新 ${res.updated_bubbles} 个气泡）`,
          'success',
        );
      }
    } catch (e) {
      onToast(`切换字体失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
    } finally {
      setBusyAction('');
    }
  };

  const runAction = async (action: 'reletter' | 'screentone' | 'ink_normalize' | 'bg_dedetail') => {
    if (action === 'bg_dedetail' && backends && !backends.comfyui.online) {
      onToast('仅背景降细节需要连接本地 ComfyUI（BiRefNet + MOSS-Image），请先启动 ComfyUI。', 'error');
      return;
    }
    setBusyAction(action);
    try {
      const res = await studioApi.pipelinePostprocess(status.project_id, {
        action,
        pages: selectedPages.length > 0 ? selectedPages : undefined,
        screentone_lpi: lpi,
        screentone_contrast: contrast,
        ...(action === 'bg_dedetail'
          ? {
              bg_dedetail_denoise: bgDenoise,
              bg_dedetail_tweaker_strength: bgTweakerStrength,
              bg_dedetail_style_strength: bgStyleStrength,
            }
          : {}),
      });
      await onRefresh();
      const skippedN = res.skipped_panels?.length || 0;
      const label =
        action === 'reletter'
          ? '智能离线写植排版完成'
          : action === 'screentone'
            ? `商业黑白网点化完成（处理 ${res.affected_panels.length} 格，原图已存档可回滚）`
            : action === 'bg_dedetail'
              ? `仅背景降细节完成（优化 ${res.affected_panels.length} 格${skippedN > 0 ? `，跳过 ${skippedN} 格` : ''}，角色像素级保留且原版可回滚）`
              : `纯黑白墨线校准完成（处理 ${res.affected_panels.length} 格，原图已存档可回滚）`;
      onToast(label, 'success');
    } catch (e) {
      onToast(`后处理失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
    } finally {
      setBusyAction('');
    }
  };

  const togglePage = (p: number) => {
    setSelectedPages((prev) => (prev.includes(p) ? prev.filter((x) => x !== p) : [...prev, p]));
  };

  return (
    <div data-testid="pipeline-step-postprocess" className="space-y-4">
      {/* Page Scope Selector */}
      {status.pages.length > 0 && (
        <div className="rounded-xl bg-studio-panel border border-studio-border p-3 flex items-center justify-between gap-2 flex-wrap">
          <div className="flex items-center gap-1.5 flex-wrap text-xs">
            <span className="text-studio-secondary font-medium mr-1">作用页范围：</span>
            <button
              type="button"
              onClick={() => setSelectedPages([])}
              className={`h-7 px-2.5 rounded-full text-xs font-medium ${
                selectedPages.length === 0
                  ? 'bg-indigo-600 text-white'
                  : 'bg-studio-surface border border-studio-border text-studio-secondary'
              }`}
            >
              全部页面 ({status.pages.length})
            </button>
            {status.pages.map((pg) => (
              <button
                key={pg.page}
                type="button"
                onClick={() => togglePage(pg.page)}
                className={`h-7 px-2.5 rounded-full text-xs font-medium ${
                  selectedPages.includes(pg.page)
                    ? 'bg-indigo-600 text-white'
                    : 'bg-studio-surface border border-studio-border text-studio-secondary'
                }`}
              >
                第 {pg.page} 页
              </button>
            ))}
          </div>

          <button
            type="button"
            onClick={onNextStep}
            className="h-8 px-3 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium flex items-center gap-1"
          >
            <span>进入质检与导出</span>
            <ArrowRight className="w-3.5 h-3.5" />
          </button>
        </div>
      )}

      {/* 4 Refined Commercial Postprocess Cards (balanced 2x2 grid for zero overflow at 1180x760+) */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {/* Card 1: Smart Offline Lettering + Quick Font Switcher */}
        <div className="rounded-xl bg-studio-panel border border-studio-border p-4 flex flex-col gap-3">
          <div className="flex items-center gap-2">
            <div className="w-8 h-8 rounded-lg studio-badge-indigo flex items-center justify-center">
              <Type className="w-4 h-4" />
            </div>
            <div>
              <div className="text-xs font-semibold text-studio-text">智能离线写植排版</div>
              <div className="text-[10.5px] text-studio-muted">避脸算法排版与漫画字体一键切换</div>
            </div>
          </div>

          <div className="rounded-lg bg-studio-surface/75 border border-studio-border p-2.5 space-y-2">
            <div className="grid grid-cols-2 gap-2">
              <div className="space-y-1 min-w-0">
                <label className="text-[10.5px] text-studio-muted block">对白字体</label>
                <select
                  data-testid="step6-speech-font-select"
                  value={speechFont}
                  onChange={(e) => {
                    setSpeechFont(e.target.value);
                    void ensureFontSpecLoaded(e.target.value, fonts);
                  }}
                  className="studio-select w-full h-7 px-1.5 text-[11px]"
                >
                  {fonts.length === 0 ? (
                    <option value={speechFont}>寒蝉半圆体</option>
                  ) : (
                    <>
                      {fontGroups.bundled.length > 0 && (
                        <optgroup label="内置商用字体">
                          {fontGroups.bundled.map((f) => (
                            <option key={f.id} value={f.id}>
                              {f.name}
                            </option>
                          ))}
                        </optgroup>
                      )}
                      {fontGroups.user.length > 0 && (
                        <optgroup label="自定义字体">
                          {fontGroups.user.map((f) => (
                            <option key={f.id} value={f.id}>
                              {f.name}
                            </option>
                          ))}
                        </optgroup>
                      )}
                      {fontGroups.system.length > 0 && (
                        <optgroup label="系统字体">
                          {fontGroups.system.map((f) => (
                            <option key={f.id} value={f.id}>
                              {f.name}
                            </option>
                          ))}
                        </optgroup>
                      )}
                    </>
                  )}
                </select>
              </div>
              <div className="space-y-1 min-w-0">
                <label className="text-[10.5px] text-studio-muted block">旁白字体</label>
                <select
                  data-testid="step6-narration-font-select"
                  value={narrationFont}
                  onChange={(e) => {
                    setNarrationFont(e.target.value);
                    void ensureFontSpecLoaded(e.target.value, fonts);
                  }}
                  className="studio-select w-full h-7 px-1.5 text-[11px]"
                >
                  {fonts.length === 0 ? (
                    <option value={narrationFont}>霞鹜文楷 Medium</option>
                  ) : (
                    <>
                      {fontGroups.bundled.length > 0 && (
                        <optgroup label="内置商用字体">
                          {fontGroups.bundled.map((f) => (
                            <option key={f.id} value={f.id}>
                              {f.name}
                            </option>
                          ))}
                        </optgroup>
                      )}
                      {fontGroups.user.length > 0 && (
                        <optgroup label="自定义字体">
                          {fontGroups.user.map((f) => (
                            <option key={f.id} value={f.id}>
                              {f.name}
                            </option>
                          ))}
                        </optgroup>
                      )}
                      {fontGroups.system.length > 0 && (
                        <optgroup label="系统字体">
                          {fontGroups.system.map((f) => (
                            <option key={f.id} value={f.id}>
                              {f.name}
                            </option>
                          ))}
                        </optgroup>
                      )}
                    </>
                  )}
                </select>
              </div>
            </div>
            <div className="flex items-center justify-between gap-2 px-2 py-1 rounded bg-studio-panel border border-studio-border text-[11.5px] text-studio-text">
              <span
                className="truncate"
                style={{ fontFamily: resolveCanvasFontFamily(speechFont, fonts) }}
              >
                对白：求求你，不要扔掉我。
              </span>
              <span
                className="truncate text-studio-secondary"
                style={{ fontFamily: resolveCanvasFontFamily(narrationFont, fonts) }}
              >
                旁白：雨夜微微闪烁。
              </span>
            </div>
            <button
              type="button"
              data-testid="step6-apply-fonts-btn"
              disabled={Boolean(busyAction) || status.pages.length === 0}
              onClick={() => void handleApplyFonts()}
              className="w-full h-8 px-3 rounded-lg studio-soft-indigo-btn text-xs font-semibold flex items-center justify-center gap-1.5 disabled:opacity-50"
            >
              {busyAction === 'apply_fonts' ? (
                <Loader2 className="w-3.5 h-3.5 animate-spin" />
              ) : (
                <Sparkles className="w-3.5 h-3.5" />
              )}
              <span>一键换字体并重绘页面</span>
            </button>
          </div>

          <button
            type="button"
            data-testid="pipeline-postprocess-reletter-btn"
            disabled={Boolean(busyAction)}
            onClick={() => void runAction('reletter')}
            className="mt-auto h-9 px-3 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-semibold flex items-center justify-center gap-1.5 disabled:opacity-50"
          >
            {busyAction === 'reletter' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Type className="w-3.5 h-3.5" />}
            <span>优化全工程气泡布局</span>
          </button>
        </div>

        {/* Card 2: Commercial Screentone Halftone */}
        <div className="rounded-xl bg-studio-panel border border-studio-border p-4 flex flex-col gap-3">
          <div className="flex items-center gap-2">
            <div className="w-8 h-8 rounded-lg studio-badge-amber flex items-center justify-center">
              <Contrast className="w-4 h-4" />
            </div>
            <div>
              <div className="text-xs font-semibold text-studio-text">商业黑白网点化 (Screentone)</div>
              <div className="text-[10.5px] text-studio-muted">日漫印刷级网点转化 · 自动保留原版可回滚</div>
            </div>
          </div>
          <div className="space-y-2.5">
            <div className="space-y-1">
              <div className="flex justify-between text-[11px]">
                <span className="text-studio-muted">网点线数 LPI</span>
                <span className="font-mono font-semibold studio-accent-text">{lpi} LPI</span>
              </div>
              <input
                type="range"
                min={45}
                max={85}
                step={5}
                value={lpi}
                onChange={(e) => setLpi(parseInt(e.target.value, 10))}
                className="studio-range w-full"
              />
            </div>
            <div className="space-y-1">
              <div className="flex justify-between text-[11px]">
                <span className="text-studio-muted">黑白对比度</span>
                <span className="font-mono font-semibold studio-accent-text">{contrast.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0.8}
                max={1.6}
                step={0.05}
                value={contrast}
                onChange={(e) => setContrast(parseFloat(e.target.value))}
                className="studio-range w-full"
              />
            </div>
          </div>
          <button
            type="button"
            data-testid="pipeline-postprocess-screentone-btn"
            disabled={Boolean(busyAction)}
            onClick={() => void runAction('screentone')}
            className="mt-auto h-9 px-3 rounded-lg studio-soft-indigo-btn text-xs font-semibold flex items-center justify-center gap-1.5 disabled:opacity-50"
          >
            {busyAction === 'screentone' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Contrast className="w-3.5 h-3.5" />}
            <span>执行黑白网点转化</span>
          </button>
        </div>

        {/* Card 3: Pure Monochrome Ink Normalization */}
        <div className="rounded-xl bg-studio-panel border border-studio-border p-4 flex flex-col gap-3">
          <div className="flex items-center gap-2">
            <div className="w-8 h-8 rounded-lg studio-badge-emerald flex items-center justify-center">
              <Sparkles className="w-4 h-4" />
            </div>
            <div>
              <div className="text-xs font-semibold text-studio-text">纯黑白墨线归一化 (Ink Normalize)</div>
              <div className="text-[10.5px] text-studio-muted">去除偏色灰雾，校准纯黑墨线与纸白</div>
            </div>
          </div>
          <p className="text-[11.5px] text-studio-secondary leading-relaxed">
            校准 AI 生图可能残留的暖黄/青灰色偏，拉升墨线锐度并统一整本黑白对比度。每次执行都会自动存档版本，随时回滚。
          </p>
          <button
            type="button"
            data-testid="pipeline-postprocess-ink-btn"
            disabled={Boolean(busyAction)}
            onClick={() => void runAction('ink_normalize')}
            className="mt-auto h-9 px-3 rounded-lg bg-studio-surface hover:bg-studio-hover border border-studio-border text-xs font-semibold text-studio-text flex items-center justify-center gap-1.5 disabled:opacity-50"
          >
            {busyAction === 'ink_normalize' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Sparkles className="w-3.5 h-3.5" />}
            <span>校准纯黑白墨线</span>
          </button>
        </div>

        {/* Card 4: BiRefNet Foreground-Protected Background-Only De-detailing */}
        <div
          data-testid="step6-bg-dedetail-card"
          className="rounded-xl bg-studio-panel border border-studio-border p-4 flex flex-col gap-3"
        >
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2 min-w-0">
              <div className="w-8 h-8 rounded-lg studio-badge-cyan flex items-center justify-center shrink-0">
                <ShieldCheck className="w-4 h-4" />
              </div>
              <div className="min-w-0">
                <div className="text-xs font-semibold text-studio-text truncate">
                  仅背景降细节（BiRefNet 角色保护）
                </div>
                <div className="text-[10.5px] text-studio-muted truncate">
                  人物前景像素级无损保留 · 仅背景去 AI 感简化
                </div>
              </div>
            </div>
            <span className="px-1.5 py-0.5 rounded studio-badge-emerald text-[10px] font-medium shrink-0">
              可回滚
            </span>
          </div>

          <div className="space-y-2">
            <div className="space-y-1">
              <div className="flex justify-between text-[11px]">
                <span className="text-studio-muted">背景降细节强度 (Denoise)</span>
                <span className="font-mono font-semibold studio-accent-text">{bgDenoise.toFixed(2)}</span>
              </div>
              <input
                type="range"
                data-testid="step6-bg-dedetail-denoise-slider"
                min={0.3}
                max={0.85}
                step={0.01}
                value={bgDenoise}
                onChange={(e) => setBgDenoise(parseFloat(e.target.value))}
                className="studio-range w-full"
              />
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div className="space-y-1">
                <div className="flex justify-between text-[11px]">
                  <span className="text-studio-muted">Detail Tweaker</span>
                  <span className="font-mono font-semibold studio-accent-text">
                    {bgTweakerStrength.toFixed(2)}
                  </span>
                </div>
                <input
                  type="range"
                  data-testid="step6-bg-dedetail-tweaker-slider"
                  min={-1.5}
                  max={0}
                  step={0.05}
                  value={bgTweakerStrength}
                  onChange={(e) => setBgTweakerStrength(parseFloat(e.target.value))}
                  className="studio-range w-full"
                />
              </div>

              <div className="space-y-1">
                <div className="flex justify-between text-[11px]">
                  <span className="text-studio-muted">背景手绘 LoRA</span>
                  <span className="font-mono font-semibold studio-accent-text">
                    {bgStyleStrength.toFixed(2)}
                  </span>
                </div>
                <input
                  type="range"
                  data-testid="step6-bg-dedetail-style-slider"
                  min={0}
                  max={1}
                  step={0.05}
                  value={bgStyleStrength}
                  onChange={(e) => setBgStyleStrength(parseFloat(e.target.value))}
                  className="studio-range w-full"
                />
              </div>
            </div>
          </div>

          <button
            type="button"
            data-testid="pipeline-postprocess-bg-dedetail-btn"
            disabled={Boolean(busyAction) || status.pages.length === 0}
            onClick={() => void runAction('bg_dedetail')}
            className="mt-auto h-9 px-3 rounded-lg bg-gradient-to-r from-cyan-600 to-indigo-600 hover:from-cyan-500 hover:to-indigo-500 text-white text-xs font-semibold flex items-center justify-center gap-1.5 shadow-sm disabled:opacity-50"
          >
            {busyAction === 'bg_dedetail' ? (
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
            ) : (
              <ShieldCheck className="w-3.5 h-3.5" />
            )}
            <span>批量仅背景降细节（保留原版可回滚）</span>
          </button>
        </div>
      </div>

      {/* Prominent Canvas Banner + Page Strip Preview */}
      <div className="rounded-xl bg-studio-panel border border-studio-border p-4 space-y-3">
        <div className="flex items-center justify-between gap-3 flex-wrap">
          <div>
            <div className="text-xs font-semibold text-studio-text">页面预览与可视化精修入口</div>
            <div className="text-[11px] text-studio-muted">点击任意页面即可直接打开交互式矢量画布微调气泡、字体与局部重绘</div>
          </div>
          <button
            type="button"
            onClick={() => onSwitchToCanvasPage(status.pages[0]?.page || 1)}
            className="h-9 px-4 rounded-lg bg-gradient-to-r from-indigo-600 to-violet-600 hover:from-indigo-500 hover:to-violet-500 text-white text-xs font-semibold flex items-center gap-1.5 shadow-sm"
          >
            <Layers className="w-4 h-4" />
            <span>进入可视化画布精细微调气泡与局部重绘</span>
            <ArrowRight className="w-3.5 h-3.5" />
          </button>
        </div>

        <div className="flex gap-3.5 overflow-x-auto studio-scroll pb-1">
          {status.pages.map((pg) => (
            <button
              key={pg.page}
              type="button"
              onClick={() => onSwitchToCanvasPage(pg.page)}
              className="w-48 shrink-0 rounded-xl bg-studio-surface hover:bg-studio-hover border border-studio-border overflow-hidden text-left transition group shadow-sm"
            >
              <div className="aspect-[3/4] bg-studio-app overflow-hidden">
                <img
                  src={pg.composed_url || pg.preview_url}
                  alt={`P${pg.page}`}
                  className="w-full h-full object-cover group-hover:scale-[1.02] transition"
                />
              </div>
              <div className="px-2 py-1.5 flex items-center justify-between text-[11px]">
                <span className="font-semibold text-studio-text">第 {pg.page} 页</span>
                <span className="font-mono text-studio-muted">
                  {pg.completed_panels}/{pg.total_panels}格
                </span>
              </div>
            </button>
          ))}
        </div>
      </div>
    </div>
  );
};

// ============================================================================
// STEP 7: 质检校验与出版导出 (Validator Score + Jump-to-Fix + Multi-Format Export)
// ============================================================================

interface StepQaExportStudioProps {
  status: PipelineStatusPayload;
  studioMode: StudioMode;
  onRefresh: () => Promise<void>;
  onJumpToStep: (step: PipelineStepId) => void;
  onOpenInpaintTarget: (t: InpaintTarget) => void;
  onSwitchToCanvas?: (page?: number) => void;
  onOpenExportModal?: () => void;
  onToast: (msg: string, kind?: 'info' | 'success' | 'error') => void;
}

export const StepQaExportStudio: React.FC<StepQaExportStudioProps> = ({
  status,
  studioMode,
  onRefresh,
  onJumpToStep,
  onOpenInpaintTarget,
  onSwitchToCanvas,
  onOpenExportModal,
  onToast,
}) => {
  const isEasy = studioMode === 'easy';
  const [qaReport, setQaReport] = useState<PipelineQaReport>(status.validation_summary);
  const [busyKey, setBusyKey] = useState<string>('');

  // Sync QA report whenever project switches or pipeline status refreshes (QA-V2-R1-06)
  useEffect(() => {
    setQaReport(status.validation_summary);
  }, [status.project_id, status.validation_summary]);

  const handleValidate = async () => {
    setBusyKey('validate');
    try {
      const rep = await studioApi.pipelineQaValidate(status.project_id);
      setQaReport(rep);
      onToast(rep.summary, rep.passed ? 'success' : 'info');
    } catch (e) {
      onToast(`体检失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
    } finally {
      setBusyKey('');
    }
  };

  const handleExportAll = async () => {
    setBusyKey('export');
    try {
      const res = await studioApi.pipelineExport(status.project_id, { export_render_queue: true });
      setQaReport(res.pipeline_status.validation_summary);
      await onRefresh();
      onToast('合页排版、出版级 PDF 与工程包导出完成！', 'success');
    } catch (e) {
      onToast(`导出失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
    } finally {
      setBusyKey('');
    }
  };

  const score = qaReport.score;
  const radius = 34;
  const circ = 2 * Math.PI * radius;
  const dashOffset = circ * (1 - score / 100);
  const scoreStroke = score >= 85 ? '#10b981' : score >= 60 ? '#f59e0b' : '#f43f5e';

  return (
    <div data-testid="pipeline-step-qa" className="space-y-4">
      {/* Easy Step 5 Quick Bubble & Publishing Hero Bar */}
      {isEasy && (
        <div className="rounded-xl bg-studio-panel border border-studio-border p-3.5 flex items-center justify-between gap-3 flex-wrap">
          <div className="space-y-0.5">
            <div className="text-xs font-semibold text-studio-text flex items-center gap-1.5">
              <Sparkles className="w-3.5 h-3.5 studio-accent-text" />
              <span>最后一步：气泡微调与多格式发布</span>
            </div>
            <p className="text-[11px] text-studio-muted">
              想拖动气泡位置或修改台词？先前往画布微调；满意后可直接一键导出高清印刷 PDF、手机条漫长图或 CBZ！
            </p>
          </div>
          <div className="flex items-center gap-2 shrink-0">
            {onSwitchToCanvas && (
              <button
                type="button"
                onClick={() => onSwitchToCanvas(status.pages[0]?.page || 1)}
                className="h-8 px-3 rounded-lg bg-studio-surface hover:bg-studio-hover border border-studio-border text-xs font-medium text-studio-text flex items-center gap-1.5"
              >
                <Layers className="w-3.5 h-3.5 studio-accent-text" />
                <span>画布微调气泡</span>
              </button>
            )}
            {onOpenExportModal && (
              <button
                type="button"
                data-testid="step7-open-export-modal-btn"
                onClick={onOpenExportModal}
                className="h-8 px-3.5 rounded-lg bg-gradient-to-r from-emerald-600 to-teal-600 hover:from-emerald-500 hover:to-teal-500 text-white text-xs font-semibold flex items-center gap-1.5 shadow-sm"
              >
                <Download className="w-3.5 h-3.5" />
                <span>打开多格式发布弹窗 (PDF / 条漫 / CBZ)</span>
              </button>
            )}
          </div>
        </div>
      )}

      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
      {/* Left 6 Cols: QA Report with Circular Score Gauge & One-Click Jump-to-Fix */}
      <div className="xl:col-span-6 rounded-xl bg-studio-panel border border-studio-border p-4 space-y-4">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <ShieldCheck className="w-4 h-4 studio-accent-text" />
            <h3 className="text-xs font-semibold text-studio-text">工程完整性与一致性体检</h3>
          </div>
          <button
            type="button"
            data-testid="pipeline-qa-validate-btn"
            disabled={Boolean(busyKey)}
            onClick={() => void handleValidate()}
            className="h-8 px-3 rounded-lg studio-soft-indigo-btn text-xs font-medium flex items-center gap-1.5"
          >
            {busyKey === 'validate' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <FileCheck2 className="w-3.5 h-3.5" />}
            <span>运行完整性体检</span>
          </button>
        </div>

        {/* Circular Score Header */}
        <div className="rounded-xl bg-studio-surface/80 border border-studio-border p-4 flex items-center gap-4">
          <svg width="84" height="84" viewBox="0 0 84 84" className="shrink-0">
            <circle cx="42" cy="42" r={radius} fill="none" stroke="currentColor" strokeWidth="7" className="text-studio-borderStrong" />
            <circle
              cx="42"
              cy="42"
              r={radius}
              fill="none"
              stroke={scoreStroke}
              strokeWidth="7"
              strokeDasharray={circ}
              strokeDashoffset={dashOffset}
              strokeLinecap="round"
              transform="rotate(-90 42 42)"
            />
            <text x="42" y="47" textAnchor="middle" fontSize="20" fontWeight="bold" fill="currentColor" className="text-studio-text">
              {score}
            </text>
          </svg>
          <div className="min-w-0 space-y-1">
            <div className="text-sm font-semibold text-studio-text">{qaReport.summary}</div>
            <div className="flex items-center gap-2 flex-wrap text-[11px]">
              <span className="px-2 py-0.5 rounded studio-badge-emerald font-mono">通过 {qaReport.passes_count}</span>
              <span className="px-2 py-0.5 rounded studio-badge-amber font-mono">建议 {qaReport.warnings_count}</span>
              <span className="px-2 py-0.5 rounded studio-badge-rose font-mono">阻塞 {qaReport.errors_count}</span>
            </div>
          </div>
        </div>

        {/* Categorized Checks with One-Click Jump to Exact Step */}
        <div className="space-y-2 max-h-[380px] overflow-y-auto studio-scroll pr-1">
          {qaReport.checks.map((chk) => (
            <div
              key={chk.id}
              className="rounded-lg bg-studio-surface/70 border border-studio-border p-2.5 flex items-start justify-between gap-2"
            >
              <div className="flex items-start gap-2 min-w-0">
                {chk.status === 'pass' ? (
                  <CheckCircle2 className="w-4 h-4 text-emerald-500 shrink-0 mt-0.5" />
                ) : chk.status === 'warn' ? (
                  <AlertTriangle className="w-4 h-4 text-amber-500 shrink-0 mt-0.5" />
                ) : (
                  <XCircle className="w-4 h-4 text-rose-500 shrink-0 mt-0.5" />
                )}
                <div className="min-w-0">
                  <div className="text-xs font-semibold text-studio-text">{chk.title}</div>
                  <div className="text-[11px] text-studio-muted leading-relaxed">{chk.detail}</div>
                </div>
              </div>
              {chk.status !== 'pass' && (
                <button
                  type="button"
                  onClick={() => onJumpToStep(chk.target_step)}
                  className="h-6 px-2 rounded studio-soft-indigo-btn text-[10.5px] font-medium whitespace-nowrap shrink-0"
                >
                  前往修复
                </button>
              )}
            </div>
          ))}
        </div>
      </div>

      {/* Right 6 Cols: Publishing Export Center + Composed Page Gallery (honest blocker gating! BB-UX-R1-09) */}
      <div className="xl:col-span-6 rounded-xl bg-studio-panel border border-studio-border p-4 space-y-4">
        <div className="flex items-center justify-between gap-2 flex-wrap">
          <div className="flex items-center gap-2">
            <Download className="w-4 h-4 studio-accent-text" />
            <h3 className="text-xs font-semibold text-studio-text">出版级合页与多格式导出</h3>
          </div>
          {qaReport.errors_count > 0 ? (
            <div className="flex items-center gap-1.5 flex-wrap">
              <button
                type="button"
                data-testid="pipeline-qa-fix-blockers-btn"
                onClick={() => {
                  const firstErr = qaReport.checks.find((c) => c.status === 'error');
                  onJumpToStep(firstErr?.target_step || 'panels');
                }}
                className="h-8 px-3.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-semibold flex items-center gap-1.5 shadow-sm"
              >
                <Sparkles className="w-3.5 h-3.5" />
                <span>
                  {(qaReport.missing_panels_count ?? 0) > 0
                    ? `前往第 5 步绘制剩余 ${qaReport.missing_panels_count} 个分格`
                    : `前往修复 ${qaReport.errors_count} 项阻塞`}
                </span>
              </button>
              <button
                type="button"
                data-testid="pipeline-export-all-btn"
                disabled={Boolean(busyKey) || status.pages.length === 0}
                onClick={() => void handleExportAll()}
                className="h-8 px-2.5 rounded-lg bg-studio-surface hover:bg-studio-hover border border-studio-border text-studio-secondary hover:text-studio-text text-[11.5px] font-medium flex items-center gap-1 disabled:opacity-50"
              >
                {busyKey === 'export' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Download className="w-3.5 h-3.5" />}
                <span>仍要导出草稿 PDF</span>
              </button>
            </div>
          ) : (
            <button
              type="button"
              data-testid="pipeline-export-all-btn"
              disabled={Boolean(busyKey) || status.pages.length === 0}
              onClick={() => void handleExportAll()}
              className="h-8 px-3.5 rounded-lg bg-gradient-to-r from-indigo-600 to-violet-600 hover:from-indigo-500 hover:to-violet-500 text-white text-xs font-semibold flex items-center gap-1.5 shadow-sm disabled:opacity-50"
            >
              {busyKey === 'export' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Sparkles className="w-3.5 h-3.5" />}
              <span>合页并导出全部出版物</span>
            </button>
          )}
        </div>

        {/* Multi-Format Artifact Download Cards */}
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5">
          <a
            href={status.artifacts.pdf_url || '#'}
            target="_blank"
            rel="noreferrer"
            onClick={(e) => {
              if (!status.artifacts.pdf_url) {
                e.preventDefault();
                onOpenExportModal?.();
              }
            }}
            className={`rounded-xl border p-3 flex flex-col gap-1.5 transition ${
              status.artifacts.pdf_url
                ? 'bg-studio-surface hover:bg-studio-hover border-emerald-500/40 text-studio-text'
                : 'bg-studio-surface/60 hover:bg-studio-surface border-studio-border text-studio-secondary cursor-pointer'
            }`}
          >
            <div className="flex items-center justify-between">
              <Download className="w-4 h-4 text-emerald-500" />
              {status.artifacts.pdf_url && <ExternalLink className="w-3 h-3 text-studio-muted" />}
            </div>
            <div className="text-xs font-semibold">高清印刷 PDF</div>
            <div className="text-[10.5px] text-studio-muted">
              {status.artifacts.pdf_url ? '点击直接打开 / 下载' : '点击去导出'}
            </div>
          </a>

          <a
            href={status.artifacts.webtoon_url || '#'}
            download
            target="_blank"
            rel="noreferrer"
            onClick={(e) => {
              if (!status.artifacts.webtoon_url) {
                e.preventDefault();
                onOpenExportModal?.();
              }
            }}
            className={`rounded-xl border p-3 flex flex-col gap-1.5 transition ${
              status.artifacts.webtoon_url
                ? 'bg-studio-surface hover:bg-studio-hover border-indigo-500/40 text-studio-text'
                : 'bg-studio-surface/60 hover:bg-studio-surface border-studio-border text-studio-secondary cursor-pointer'
            }`}
          >
            <div className="flex items-center justify-between">
              <Smartphone className="w-4 h-4 studio-accent-text" />
              {status.artifacts.webtoon_url && <Download className="w-3 h-3 text-studio-muted" />}
            </div>
            <div className="text-xs font-semibold">手机条漫长图 PNG</div>
            <div className="text-[10.5px] text-studio-muted">
              {status.artifacts.webtoon_url ? '无缝竖屏长图，点击下载' : '点击打开多格式导出'}
            </div>
          </a>

          <a
            href={status.artifacts.cbz_url || '#'}
            download
            onClick={(e) => {
              if (!status.artifacts.cbz_url) {
                e.preventDefault();
                onOpenExportModal?.();
              }
            }}
            className={`rounded-xl border p-3 flex flex-col gap-1.5 transition ${
              status.artifacts.cbz_url
                ? 'bg-studio-surface hover:bg-studio-hover border-amber-500/40 text-studio-text'
                : 'bg-studio-surface/60 hover:bg-studio-surface border-studio-border text-studio-secondary cursor-pointer'
            }`}
          >
            <div className="flex items-center justify-between">
              <FileArchive className="w-4 h-4 studio-amber-text" />
              {status.artifacts.cbz_url && <Download className="w-3 h-3 text-studio-muted" />}
            </div>
            <div className="text-xs font-semibold">通用漫画包 (.cbz)</div>
            <div className="text-[10.5px] text-studio-muted">
              {status.artifacts.cbz_url ? '兼容各类漫画阅读器' : '点击打开多格式导出'}
            </div>
          </a>
        </div>

        {!isEasy && (status.artifacts.desu_zip_url || status.artifacts.render_queue_url || onOpenExportModal) && (
          <div className="flex items-center justify-between gap-2 flex-wrap pt-1 border-t border-studio-border text-[11px]">
            <div className="flex items-center gap-3">
              {status.artifacts.desu_zip_url && (
                <a href={status.artifacts.desu_zip_url} download className="studio-accent-text hover:underline flex items-center gap-1">
                  <FileArchive className="w-3.5 h-3.5" />
                  <span>分层工程包 (.zip)</span>
                </a>
              )}
              {status.artifacts.render_queue_url && (
                <a href={status.artifacts.render_queue_url} target="_blank" rel="noreferrer" className="studio-amber-text hover:underline flex items-center gap-1">
                  <FileCode2 className="w-3.5 h-3.5" />
                  <span>渲染队列 (.json)</span>
                </a>
              )}
            </div>
            {onOpenExportModal && (
              <button
                type="button"
                data-testid="step7-pro-export-modal-btn"
                onClick={onOpenExportModal}
                className="h-7 px-2.5 rounded-md studio-soft-indigo-btn text-[11px] font-semibold flex items-center gap-1"
              >
                <Download className="w-3 h-3" />
                <span>多格式发布弹窗</span>
              </button>
            )}
          </div>
        )}

        {/* Final Composed Pages Gallery (Click to Open Page-Level Inpaint!) */}
        <div className="space-y-2">
          <div className="flex items-center justify-between text-[11px]">
            <span className="font-semibold text-studio-secondary">
              最终成品页画廊 ({status.artifacts.composed_pages.length} 页)
            </span>
            <span className="text-studio-muted">支持点击整页局部重绘精修</span>
          </div>
          {status.artifacts.composed_pages.length === 0 ? (
            <div className="rounded-xl bg-studio-surface/50 border border-dashed border-studio-borderStrong p-8 text-center text-xs text-studio-muted">
              点击上方「合页并导出全部出版物」即可合成完整成品页与 PDF。
            </div>
          ) : (
            <div className="grid grid-cols-2 sm:grid-cols-3 gap-2.5">
              {status.artifacts.composed_pages.map((cp) => (
                <div
                  key={cp.page}
                  className="rounded-lg bg-studio-surface border border-studio-border overflow-hidden group relative"
                >
                  <div className="aspect-[3/4] bg-studio-app overflow-hidden">
                    <img src={cp.url} alt={`成品第 ${cp.page} 页`} className="w-full h-full object-cover" />
                  </div>
                  <div className="px-2 py-1.5 flex items-center justify-between">
                    <span className="text-[11px] font-semibold text-studio-text">第 {cp.page} 页</span>
                    <button
                      type="button"
                      onClick={() =>
                        onOpenInpaintTarget({
                          kind: 'page',
                          projectId: status.project_id,
                          targetId: String(cp.page),
                          label: `成品页 第 ${cp.page} 页`,
                          imageUrl: cp.url,
                        })
                      }
                      className="text-[10.5px] studio-accent-text hover:underline flex items-center gap-0.5"
                    >
                      <Paintbrush className="w-3 h-3" />
                      <span>局部修图</span>
                    </button>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
      </div>
    </div>
  );
};
