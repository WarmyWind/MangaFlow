import React, { useEffect, useRef, useState } from 'react';
import { isActiveGeneration } from '../utils/formatters';
import {
  Activity,
  CheckCircle2,
  Download,
  ExternalLink,
  FastForward,
  Layers,
  Loader2,
  PauseCircle,
  Play,
  StopCircle,
  Terminal,
  X,
  XCircle,
} from 'lucide-react';
import { studioApi } from '../api/client';
import { qaScoreToneClass } from './VisualQaPanel';
import { WORKFLOW_GATE_META } from '../utils/workflowGates';
import type {
  JobPageSnapshot,
  JobPanelSnapshot,
  JobState,
  ProjectWorkflowGatesResponse,
  WorkflowGateId,
} from '../types/studio';

export type ProgressDrawerTab = 'pages' | 'logs';

interface LiveProgressDrawerProps {
  open: boolean;
  job: JobState | null;
  activeTab: ProgressDrawerTab;
  onTabChange: (tab: ProgressDrawerTab) => void;
  onJobUpdate: (job: JobState) => void;
  onOpenProjectPage: (projectId: string, page: number) => void;
  onJumpToGateReview?: (projectId: string, gateId: WorkflowGateId) => void;
  onClose: () => void;
}

const STAGES = [
  { id: 'initializing', label: '初始化' },
  { id: 'planning', label: '分镜规划' },
  { id: 'drawing', label: '逐页绘制' },
  { id: 'composing', label: '嵌字合页' },
  { id: 'done', label: '全部完成' },
];

export const LiveProgressDrawer: React.FC<LiveProgressDrawerProps> = ({
  open,
  job,
  activeTab,
  onTabChange,
  onJobUpdate,
  onOpenProjectPage,
  onJumpToGateReview,
  onClose,
}) => {
  const jobRef = useRef<JobState | null>(job);
  const onJobUpdateRef = useRef(onJobUpdate);
  const mountedRef = useRef(true);
  jobRef.current = job;
  onJobUpdateRef.current = onJobUpdate;

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  // Stable SSE subscription — strictly keyed on [jobId, isActive] with ZERO reconnect storms!
  const jobId = job?.id ?? '';
  const isActive = isActiveGeneration(job);
  const [cancelId, setCancelId] = useState('');
  const [cancelError, setCancelError] = useState('');
  const [gateState, setGateState] = useState<ProjectWorkflowGatesResponse | null>(null);
  const [gateBusy, setGateBusy] = useState<'confirm' | 'auto' | null>(null);
  const [gateError, setGateError] = useState('');
  const cancelling = isActive && (cancelId === jobId || job?.cancel_requested || job?.status === 'cancelling');
  const completed = job?.status === 'done' || job?.status === 'completed';
  const activeGateId: WorkflowGateId | null =
    job?.awaiting_gate ||
    job?.workflow_gates?.awaiting_gate ||
    (job?.status === 'paused' || job?.phase === 'awaiting_confirmation' ? gateState?.awaiting_gate || null : null);
  const isPausedAtGate = Boolean(
    job && !completed && (job.status === 'paused' || job.phase === 'awaiting_confirmation' || activeGateId),
  );
  const activeGateMeta = activeGateId ? WORKFLOW_GATE_META[activeGateId] : null;
  const stageLabel = !job ? '' : completed ? '漫画生成完成！'
    : isPausedAtGate ? `已暂停等待确认：${activeGateMeta?.title || activeGateId || '人工核对'}`
    : job.status === 'cancelled' ? '任务已停止'
    : job.status === 'failed' ? '生成失败'
    : cancelling ? '正在终止任务（等待当前 ComfyUI 步完成）'
    : job.status === 'queued' || job.stage === 'queued' ? '任务已排队，等待开始'
    : job.stage_label || (job.pages.length ? '正在绘制漫画' : '正在解析参考源并规划分镜…');

  useEffect(() => {
    setCancelError('');
    setCancelId('');
    setGateError('');
    setGateState(null);
  }, [jobId]);

  // Fetch authoritative per-project HIL gate status whenever a job is paused at a confirmation gate
  useEffect(() => {
    if (!open || !job?.project_id || !isPausedAtGate) return;
    let cancelled = false;
    void studioApi
      .getProjectWorkflowGates(job.project_id)
      .then((res) => {
        if (!cancelled) setGateState(res);
      })
      .catch(() => {
        // graceful fallback to job.awaiting_gate when endpoint is unavailable in lightweight mocks
      });
    return () => {
      cancelled = true;
    };
  }, [open, job?.project_id, isPausedAtGate, job?.awaiting_gate]);

  // A cancel acknowledgement can precede the worker's final event.
  useEffect(() => {
    if (!cancelling) return;
    let stopped = false;
    let timer: number;
    const reconcile = async () => {
      try {
        const latest = await studioApi.getJob(jobId);
        if (stopped || jobRef.current?.id !== jobId || !isActiveGeneration(jobRef.current)) return;
        if (!isActiveGeneration(latest)) {
          onJobUpdateRef.current(latest);
          return;
        }
      } catch {
        // Keep the SSE subscription and retry transient GET failures.
      }
      if (!stopped) timer = window.setTimeout(reconcile, 1500);
    };
    timer = window.setTimeout(reconcile, 750);
    return () => { stopped = true; window.clearTimeout(timer); };
  }, [cancelling, jobId]);

  useEffect(() => {
    if (!jobId || !isActive) return;

    let closed = false;
    const es = new EventSource(`/api/workbench/jobs/${encodeURIComponent(jobId)}/events`);

    const applyPatch = (updater: (cur: JobState) => JobState) => {
      const cur = jobRef.current;
      if (closed || !cur || cur.id !== jobId || !isActiveGeneration(cur)) return;
      const next = updater(cur);
      jobRef.current = next;
      onJobUpdateRef.current(next);
    };

    const fetchFullOnce = async (allowAfterStreamClose = false) => {
      if (!allowAfterStreamClose && closed) return;
      if (!mountedRef.current) return;
      try {
        const latest = await studioApi.getJob(jobId);
        if (mountedRef.current && jobRef.current?.id === jobId && (allowAfterStreamClose || !closed)
          && (isActiveGeneration(jobRef.current) || !isActiveGeneration(latest))) {
          jobRef.current = latest;
          onJobUpdateRef.current(latest);
        }
      } catch {
        // ignore transient network error
      }
    };

    const parseData = (ev: MessageEvent): Record<string, unknown> => {
      try {
        const raw = JSON.parse(String(ev.data)) as Record<string, unknown>;
        return (raw.data && typeof raw.data === 'object' ? (raw.data as Record<string, unknown>) : raw);
      } catch {
        return {};
      }
    };

    es.addEventListener('snapshot', (ev) => {
      try {
        const snap = JSON.parse(String((ev as MessageEvent).data)) as JobState;
        if (!closed && snap?.id === jobId && jobRef.current?.id === jobId && isActiveGeneration(jobRef.current)) {
          jobRef.current = snap;
          onJobUpdateRef.current(snap);
        }
      } catch {
        // ignore
      }
    });

    es.addEventListener('stage_change', (ev) => {
      const d = parseData(ev as MessageEvent);
      applyPatch((cur) => ({
        ...cur,
        stage: String(d.stage ?? cur.stage),
        stage_label: String(d.label ?? cur.stage_label),
        overall_pct: typeof d.overall_pct === 'number' ? d.overall_pct : cur.overall_pct,
      }));
    });

    es.addEventListener('manifest_ready', (ev) => {
      const d = parseData(ev as MessageEvent);
      if (Array.isArray(d.pages)) {
        applyPatch((cur) => ({ ...cur, pages: d.pages as JobPageSnapshot[] }));
      }
    });

    es.addEventListener('page_progress', (ev) => {
      const d = parseData(ev as MessageEvent);
      const pg = d.page as JobPageSnapshot | undefined;
      applyPatch((cur) => ({
        ...cur,
        overall_pct: typeof d.overall_pct === 'number' ? d.overall_pct : cur.overall_pct,
        pages: pg ? cur.pages.map((p) => (p.page === pg.page ? pg : p)) : cur.pages,
      }));
    });

    es.addEventListener('panel_progress', (ev) => {
      const d = parseData(ev as MessageEvent);
      const pgNum = Number(d.page || 0);
      const pnl = d.panel as JobPanelSnapshot | undefined;
      applyPatch((cur) => ({
        ...cur,
        stage_label: typeof d.stage_label === 'string' ? d.stage_label : cur.stage_label,
        overall_pct: typeof d.overall_pct === 'number' ? d.overall_pct : cur.overall_pct,
        pages:
          pgNum && pnl
            ? cur.pages.map((p) =>
                p.page === pgNum
                  ? {
                      ...p,
                      progress_pct: typeof d.page_pct === 'number' ? d.page_pct : p.progress_pct,
                      panels: p.panels.map((x) => (x.id === pnl.id ? pnl : x)),
                    }
                  : p,
              )
            : cur.pages,
      }));
    });

    es.addEventListener('panel_completed', (ev) => {
      const d = parseData(ev as MessageEvent);
      const pg = d.page as JobPageSnapshot | undefined;
      applyPatch((cur) => ({
        ...cur,
        overall_pct: typeof d.overall_pct === 'number' ? d.overall_pct : cur.overall_pct,
        pages: pg ? cur.pages.map((p) => (p.page === pg.page ? pg : p)) : cur.pages,
      }));
    });

    es.addEventListener('page_completed', (ev) => {
      const d = parseData(ev as MessageEvent);
      const pg = d.page as JobPageSnapshot | undefined;
      applyPatch((cur) => ({
        ...cur,
        overall_pct: typeof d.overall_pct === 'number' ? d.overall_pct : cur.overall_pct,
        pages: pg ? cur.pages.map((p) => (p.page === pg.page ? pg : p)) : cur.pages,
      }));
      void fetchFullOnce();
    });

    es.addEventListener('log', (ev) => {
      const d = parseData(ev as MessageEvent);
      const msg = typeof d.message === 'string' ? d.message : '';
      if (msg) {
        applyPatch((cur) => ({
          ...cur,
          logs: [...cur.logs, msg].slice(-200),
        }));
      }
    });

    const onTerminal = (nextStatus: 'done' | 'failed' | 'cancelled') => (ev: Event) => {
      const d = parseData(ev as MessageEvent);
      const fallbackLabel =
        nextStatus === 'done'
          ? '漫画生成完成！'
          : nextStatus === 'cancelled'
          ? '任务已中止'
          : typeof d.error === 'string' && d.error
          ? `生成失败：${d.error}`
          : '生成失败';
      applyPatch((cur) => ({
        ...cur,
        status: nextStatus,
        stage: nextStatus === 'done' ? 'done' : cur.stage,
        stage_label:
          typeof d.stage_label === 'string' && d.stage_label.trim()
            ? d.stage_label
            : fallbackLabel,
        overall_pct: nextStatus === 'done' ? 100 : cur.overall_pct,
        pages: Array.isArray(d.pages) && d.pages.length > 0 ? (d.pages as JobPageSnapshot[]) : cur.pages,
        pdf_url: typeof d.pdf_url === 'string' ? d.pdf_url : cur.pdf_url,
        desu_zip: typeof d.desu_zip === 'string' ? d.desu_zip : cur.desu_zip,
        qa_summary:
          d.qa_summary && typeof d.qa_summary === 'object'
            ? (d.qa_summary as JobState['qa_summary'])
            : cur.qa_summary,
        error: typeof d.error === 'string' ? d.error : cur.error,
      }));
      es.close();
      // Reconcile full snapshot using mountedRef so SSE cleanup (`closed = true`) NEVER aborts it!
      void fetchFullOnce(true);
    };

    es.addEventListener('quality_gate_completed', (ev) => {
      const d = parseData(ev as MessageEvent);
      if (d && typeof d === 'object') {
        applyPatch((cur) => ({
          ...cur,
          quality_gate: d as JobState['quality_gate'],
        }));
      }
    });

    es.addEventListener('workflow_gate_paused', (ev) => {
      const d = parseData(ev as MessageEvent);
      const gateId = String(d.awaiting_gate ?? d.gate_id ?? d.gate ?? '');
      const meta = WORKFLOW_GATE_META[gateId];
      applyPatch((cur) => ({
        ...cur,
        status: 'paused',
        phase: 'awaiting_confirmation',
        awaiting_gate: gateId || cur.awaiting_gate || null,
        stage_label:
          typeof d.stage_label === 'string' && d.stage_label.trim()
            ? d.stage_label
            : `已暂停等待确认：${meta?.title || gateId || '人工核对'}`,
      }));
      es.close();
      void fetchFullOnce(true);
    });

    es.addEventListener('job_completed', onTerminal('done'));
    es.addEventListener('job_failed', onTerminal('failed'));
    es.addEventListener('job_cancelled', onTerminal('cancelled'));

    return () => {
      closed = true;
      es.close();
    };
  }, [jobId, isActive]);

  if (!open) return null;

  const stageIndex = (() => {
    if (!job) return 0;
    if (completed) return 4;
    if (job.stage === 'composing') return 3;
    if (job.stage === 'drawing') return 2;
    if (['planning', 'parsing'].includes(job.stage) || ['planning', 'parsing'].includes(job.status)) return 1;
    return 0;
  })();

  const handleCancel = async () => {
    if (!job || !isActive || cancelling) return;
    setCancelError('');
    setCancelId(job.id);
    try {
      await studioApi.cancelJob(job.id);
    } catch (err) {
      if (jobRef.current?.id === job.id && isActiveGeneration(jobRef.current)) {
        setCancelId('');
        setCancelError(`终止请求失败，请重试。 ${err instanceof Error ? err.message : String(err)}`);
      }
    }
  };

  const handleConfirmGateAndResume = async (autoApproveRest: boolean) => {
    if (!job?.project_id || !activeGateId || gateBusy) return;
    setGateError('');
    setGateBusy(autoApproveRest ? 'auto' : 'confirm');
    try {
      const gateRes = await studioApi.updateProjectWorkflowGates(job.project_id, {
        confirm_gate: activeGateId,
        ...(autoApproveRest ? { auto_approve: true, pause_at_gates: [] } : {}),
      });
      setGateState(gateRes);
      if (gateRes.job && gateRes.job.id) {
        onJobUpdate(gateRes.job);
      } else {
        const resumed = await studioApi.continueProjectPages(job.project_id, {
          resume_paused_job: true,
          confirmed_gate: activeGateId,
          workflow_gates: {
            auto_approve: autoApproveRest ? true : gateRes.auto_approve,
            pause_at_gates: autoApproveRest ? [] : gateRes.pause_at_gates,
            confirmed_gates: gateRes.confirmed_gates,
          },
        });
        onJobUpdate(resumed);
      }
    } catch (err) {
      setGateError(`确认并继续失败：${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setGateBusy(null);
    }
  };

  return (
    <>
      <div onClick={onClose} className="fixed inset-0 top-[48px] bg-black/30 z-30" />
      <div
        data-testid="live-progress-drawer"
        data-status={cancelling ? 'cancelling' : completed ? 'completed' : job?.status ?? 'idle'}
        className="fixed top-[48px] bottom-0 right-0 z-40 w-full max-w-2xl bg-studio-panel border-l border-studio-borderStrong shadow-float flex flex-col"
      >
        {/* Header */}
        <div className="min-h-[56px] gap-3 px-5 py-2.5 border-b border-studio-border flex items-center justify-between shrink-0">
          <div className="flex items-center gap-2.5 min-w-0 flex-1">
            <Activity
              className={`w-4 h-4 shrink-0 ${
                isActive ? 'text-emerald-500 animate-pulse' : 'studio-accent-text'
              }`}
            />
            <div className="min-w-0 flex-1">
              <h3 className="text-[14px] leading-5 font-semibold text-studio-text truncate" title={job?.title}>
                {job ? `实时绘制进度 · ${job.title}` : '实时绘制进度'}
              </h3>
              {job && <p className="text-[12px] leading-5 text-studio-secondary truncate" title={stageLabel}>
                {stageLabel} · {job.provider}
              </p>}
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="关闭进度抽屉"
            className="w-8 h-8 shrink-0 rounded-lg hover:bg-studio-surface flex items-center justify-center text-studio-muted hover:text-studio-text"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Overall Progress + Stage Pipeline (when a job exists) */}
        {job && (
          <div className="px-5 py-3 border-b border-studio-border space-y-2.5 shrink-0 bg-studio-surface/55">
            <div className="flex items-center justify-between text-xs">
              <div className="flex items-center gap-2 min-w-0">
                {completed ? (
                  <CheckCircle2 className="w-4 h-4 text-emerald-500 shrink-0" />
                ) : isPausedAtGate ? (
                  <PauseCircle className="w-4 h-4 text-amber-500 shrink-0" />
                ) : job.status === 'failed' || job.status === 'cancelled' ? (
                  <XCircle className="w-4 h-4 text-rose-500 shrink-0" />
                ) : (
                  <Loader2 className="w-4 h-4 text-indigo-500 animate-spin shrink-0" />
                )}
                <span role="status" className="font-medium text-[13px] text-studio-text break-words">{stageLabel}</span>
              </div>
              <span className="font-mono font-semibold studio-accent-text shrink-0">{job.overall_pct}%</span>
            </div>

            <div className="h-2 rounded-full bg-studio-panel overflow-hidden border border-studio-border">
              <div
                className={`h-full transition-all duration-300 ${
                  job.status === 'failed'
                    ? 'bg-rose-500'
                    : completed
                      ? 'bg-emerald-500'
                      : 'bg-gradient-to-r from-indigo-500 to-violet-500'
                }`}
                style={{ width: `${Math.max(2, job.overall_pct)}%` }}
              />
            </div>

            <div className="grid grid-cols-5 gap-1">
              {STAGES.map((st, idx) => (
                <div
                  key={st.id}
                  className={`text-center py-1 rounded text-[10.5px] font-medium ${
                    idx < stageIndex
                      ? 'studio-badge-emerald'
                      : idx === stageIndex
                        ? 'studio-badge-indigo'
                        : 'bg-studio-panel border border-studio-border text-studio-muted'
                  }`}
                >
                  {st.label}
                </div>
              ))}
            </div>

            {isPausedAtGate && activeGateId && (
              <div
                data-testid="live-paused-gate-banner"
                className="rounded-xl bg-amber-500/10 border border-amber-500/45 p-3 space-y-2.5"
              >
                <div className="flex items-start justify-between gap-2">
                  <div className="space-y-0.5 min-w-0">
                    <div className="text-xs font-bold text-studio-text flex items-center gap-1.5">
                      <PauseCircle className="w-4 h-4 text-amber-500 shrink-0" />
                      <span>已暂停等待确认：{activeGateMeta?.title || activeGateId}</span>
                    </div>
                    <p className="text-[11px] text-studio-secondary leading-relaxed">
                      {activeGateMeta?.checklistHint || '请核对当前阶段成果无误后点击继续，避免盲目消耗显存返工。'}
                    </p>
                  </div>
                  <span className="px-2 py-0.5 rounded-full studio-badge-amber text-[10px] font-mono shrink-0">
                    {activeGateId}
                  </span>
                </div>

                <div className="flex items-center flex-wrap gap-2">
                  <button
                    type="button"
                    data-testid="gate-jump-review-btn"
                    onClick={() => {
                      if (onJumpToGateReview) {
                        onJumpToGateReview(job.project_id, activeGateId);
                      } else {
                        onOpenProjectPage(job.project_id, 1);
                      }
                      onClose();
                    }}
                    className="h-8 px-3 rounded-lg bg-studio-panel hover:bg-studio-hover border border-studio-borderStrong text-xs font-medium text-studio-text flex items-center gap-1.5"
                  >
                    <ExternalLink className="w-3.5 h-3.5 studio-accent-text" />
                    <span>{activeGateMeta?.reviewCtaLabel || '前往核对成果'}</span>
                  </button>
                  <button
                    type="button"
                    data-testid="gate-confirm-continue-btn"
                    disabled={gateBusy !== null}
                    onClick={() => void handleConfirmGateAndResume(false)}
                    className="h-8 px-3.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-semibold flex items-center gap-1.5 disabled:opacity-50"
                  >
                    {gateBusy === 'confirm' ? (
                      <Loader2 className="w-3.5 h-3.5 animate-spin" />
                    ) : (
                      <Play className="w-3.5 h-3.5" />
                    )}
                    <span>确认无误，继续下一阶段</span>
                  </button>
                  <button
                    type="button"
                    data-testid="gate-auto-approve-rest-btn"
                    disabled={gateBusy !== null}
                    onClick={() => void handleConfirmGateAndResume(true)}
                    className="h-8 px-3 rounded-lg studio-badge-emerald hover:opacity-90 border border-emerald-500/35 text-xs font-medium flex items-center gap-1.5 disabled:opacity-50"
                  >
                    {gateBusy === 'auto' ? (
                      <Loader2 className="w-3.5 h-3.5 animate-spin" />
                    ) : (
                      <FastForward className="w-3.5 h-3.5" />
                    )}
                    <span>后续无需确认，全自动跑完</span>
                  </button>
                </div>

                {gateError && (
                  <div role="alert" className="rounded-lg studio-error-banner px-2.5 py-1.5 text-[11px]">
                    {gateError}
                  </div>
                )}
              </div>
            )}

            {job.quality_gate && (
              <div
                data-testid="live-quality-gate-banner"
                className="rounded-lg bg-studio-panel border border-studio-border px-3 py-2 flex items-center justify-between gap-2 flex-wrap text-[11px]"
              >
                <div className="flex items-center gap-1.5 font-semibold text-studio-text">
                  <span
                    className={`px-1.5 py-0.5 rounded-full text-[9.5px] font-bold ${
                      job.quality_gate.ready_for_release ? 'qa-pill-green' : 'qa-pill-amber'
                    }`}
                  >
                    {job.quality_gate.ready_for_release ? '自动自愈达标' : '自愈完成'}
                  </span>
                  <span className="font-mono">
                    VQA {Math.round(job.quality_gate.before_vqa ?? job.quality_gate.vqa_before ?? 0)}→
                    {Math.round(job.quality_gate.after_vqa ?? job.quality_gate.vqa_after ?? 0)}
                  </span>
                  <span className="text-studio-muted">·</span>
                  <span className="font-mono">
                    画风锁 {(job.quality_gate.before_sl ?? job.quality_gate.style_before ?? 0).toFixed(1)}→
                    {(job.quality_gate.after_sl ?? job.quality_gate.style_after ?? 0).toFixed(1)}
                  </span>
                </div>
                <div className="text-[10px] text-studio-secondary font-mono">
                  {job.quality_gate.anchor_panel_id ? `锚点 ${job.quality_gate.anchor_panel_id} · ` : ''}
                  自愈 {(job.quality_gate.repaired_panels || []).length} 格
                </div>
              </div>
            )}

            {isActive && cancelError && <div role="alert" className="studio-error-banner px-3 py-2 text-[13px]">{cancelError}</div>}
            {job.error && (
              <div className="rounded-lg studio-error-banner px-3 py-2 text-xs">{job.error}</div>
            )}
          </div>
        )}

        {/* Sub Tabs */}
        <div className="px-5 pt-2.5 border-b border-studio-border flex items-center gap-4 shrink-0">
          <button
            type="button"
            data-testid="progress-tab-pages"
            onClick={() => onTabChange('pages')}
            className={`pb-2 px-1 text-xs font-semibold border-b-2 transition ${
              activeTab === 'pages'
                ? 'border-indigo-500 studio-accent-text'
                : 'border-transparent text-studio-muted hover:text-studio-text'
            }`}
          >
            逐页实况 ({job?.pages.length ?? 0})
          </button>
          <button
            type="button"
            data-testid="progress-tab-logs"
            onClick={() => onTabChange('logs')}
            className={`pb-2 px-1 text-xs font-semibold border-b-2 transition ${
              activeTab === 'logs'
                ? 'border-indigo-500 studio-accent-text'
                : 'border-transparent text-studio-muted hover:text-studio-text'
            }`}
          >
            运行日志 ({job?.logs.length ?? 0})
          </button>
        </div>

        {/* Body */}
        <div className="flex-1 min-h-0 overflow-y-auto studio-scroll p-5">
          {activeTab === 'pages' && (
            !job ? (
              <div className="h-full min-h-[260px] flex flex-col items-center justify-center text-center p-6">
                <div className="w-12 h-12 rounded-2xl studio-badge-indigo flex items-center justify-center mb-3">
                  <Layers className="w-6 h-6" />
                </div>
                <div className="text-sm font-semibold text-studio-text">当前暂无批量绘制任务</div>
                <p className="text-xs text-studio-muted mt-1.5 max-w-sm leading-relaxed">
                  点击顶部「一键生成漫画」启动小说漫改或漫画重绘后，这里将实时呈现逐页预览图与每格采样进度。
                </p>
              </div>
            ) : !job.pages.length ? (
              <div data-testid="progress-no-pages" className="h-full flex flex-col items-center justify-center gap-3 text-center p-6">
                {isActive && <Loader2 className="w-6 h-6 animate-spin motion-reduce:animate-none studio-accent-text" />}
                <h4 className="text-[15px] font-semibold text-studio-text break-all">{job.title}</h4>
                <p className="text-[13px] text-studio-secondary">{stageLabel}</p>
                {isActive && !cancelling && <p className="text-[12px] text-studio-secondary">分镜就绪后将在这里显示逐页进度。</p>}
              </div>
            ) : (
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                {job.pages.map((pg) => {
                  const orderedPanels = [...pg.panels].sort((a, b) => a.index_in_page - b.index_in_page);
                  return (
                    <div
                      key={pg.page}
                      className="rounded-xl bg-studio-surface border border-studio-border overflow-hidden flex flex-col"
                    >
                      <button
                        type="button"
                        onClick={() => {
                          onOpenProjectPage(job.project_id, pg.page);
                          onClose();
                        }}
                        title="点击在画布中打开并立即精修该页"
                        className="relative aspect-[210/297] w-full bg-white overflow-hidden group"
                      >
                        <img
                          src={pg.preview_url}
                          alt={`Page ${pg.page}`}
                          className="w-full h-full object-contain"
                        />
                        <div className="absolute inset-0 bg-indigo-950/60 opacity-0 group-hover:opacity-100 flex items-center justify-center transition">
                          <span className="px-3 py-1.5 rounded-lg bg-indigo-600 text-white text-xs font-medium flex items-center gap-1.5 shadow">
                            <ExternalLink className="w-3.5 h-3.5" />
                            <span>立即进入画布微调</span>
                          </span>
                        </div>
                      </button>

                      <div className="p-3 space-y-2">
                        <div className="flex items-center justify-between text-xs">
                          <span className="font-semibold text-studio-text">第 {pg.page} 页</span>
                          <span className="font-mono text-[11px] font-semibold studio-accent-text">
                            {pg.completed_panels}/{pg.total_panels} 格 ({pg.progress_pct}%)
                          </span>
                        </div>
                        <div className="flex flex-wrap gap-1">
                          {orderedPanels.map((pnl) => (
                            <span
                              key={pnl.id}
                              className={`px-1.5 py-0.5 rounded text-[10px] font-mono inline-flex items-center gap-1 ${
                                typeof pnl.qa_score === 'number'
                                  ? qaScoreToneClass(pnl.qa_score)
                                  : pnl.status === 'done'
                                    ? 'studio-badge-emerald'
                                    : isActive && !cancelling && pnl.status === 'drawing'
                                      ? 'studio-badge-indigo animate-pulse'
                                      : 'studio-badge-neutral'
                              }`}
                            >
                              <span>
                                #{pnl.index_in_page} {pnl.id}
                                {pnl.status === 'drawing' && pnl.max_steps > 0
                                  ? ` ${pnl.step}/${pnl.max_steps}`
                                  : ''}
                              </span>
                              {typeof pnl.qa_score === 'number' && (
                                <span className="font-bold">· {Math.round(pnl.qa_score)}分</span>
                              )}
                            </span>
                          ))}
                        </div>
                      </div>
                    </div>
                  );
                })}
              </div>
            )
          )}

          {activeTab === 'logs' && (
            <div className="rounded-xl studio-code-block p-3 font-mono text-[11px] space-y-1 min-h-[260px]">
              {!job || job.logs.length === 0 ? (
                <div className="text-slate-400 flex items-center gap-1.5">
                  <Terminal className="w-3.5 h-3.5" />
                  <span>等待任务日志输出…</span>
                </div>
              ) : (
                job.logs.map((line, i) => (
                  <div key={i} className="leading-relaxed break-all">
                    {line}
                  </div>
                ))
              )}
            </div>
          )}
        </div>

        {/* Footer */}
        {job && (
          <div className="h-14 px-5 border-t border-studio-border flex items-center justify-between shrink-0 bg-studio-panel">
            <div>
              {isActive && (
                <button
                  type="button"
                  data-testid="progress-cancel"
                  disabled={cancelling}
                  onClick={() => void handleCancel()}
                  className="h-8 px-3 rounded-lg studio-danger-btn text-[13px] font-medium flex items-center gap-1.5 disabled:opacity-60 disabled:cursor-wait"
                >
                  <StopCircle className="w-3.5 h-3.5" />
                  <span>{cancelling ? '正在终止…' : '中止任务'}</span>
                </button>
              )}
            </div>
            <div className="flex items-center gap-2">
              {job.pdf_url && (
                <a
                  href={job.pdf_url}
                  target="_blank"
                  rel="noreferrer"
                  className="h-8 px-3 rounded-lg bg-studio-surface hover:bg-studio-hover border border-studio-border text-xs font-medium text-studio-text flex items-center gap-1.5"
                >
                  <Download className="w-3.5 h-3.5 studio-emerald-text" />
                  <span>下载 PDF</span>
                </a>
              )}
              <button
                type="button"
                disabled={!job.pages.length}
                onClick={() => {
                  onOpenProjectPage(job.project_id, 1);
                  onClose();
                }}
                className="disabled:opacity-50 h-8 px-3.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-medium flex items-center gap-1.5"
              >
                <ExternalLink className="w-3.5 h-3.5" />
                <span>在画布打开工程</span>
              </button>
            </div>
          </div>
        )}
      </div>
    </>
  );
};
