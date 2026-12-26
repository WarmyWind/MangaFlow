import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Clapperboard,
  Cloud,
  Coins,
  Film,
  Loader2,
  Play,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  X,
} from 'lucide-react';
import { studioApi } from '../api/client';
import type {
  AnimaticBeat,
  AnimaticCloudClip,
  BeatGflowVideoResponse,
  GflowStatusResponse,
  ProjectDetail,
} from '../types/studio';

interface GflowBeatUpgradePanelProps {
  project: ProjectDetail;
  beats?: AnimaticBeat[];
  initialPage?: number;
  initialPanelId?: string;
  defaultAspect?: '16:9' | '9:16';
  compact?: boolean;
  onClipsChanged?: (clips: AnimaticCloudClip[]) => void;
  onClose?: () => void;
  onToast: (msg: string, kind?: 'info' | 'success' | 'error') => void;
}

interface NormalizedModelOption {
  id: string;
  label: string;
}

const FALLBACK_VIDEO_MODELS: NormalizedModelOption[] = [
  { id: 'veo-lite', label: 'Veo 3.1 Lite (推荐 · 低点数高效)' },
  { id: 'omni-1.2-flash', label: 'Omni 1.2 Flash (快速运镜)' },
];

export const GflowBeatUpgradePanel: React.FC<GflowBeatUpgradePanelProps> = ({
  project,
  beats,
  initialPage,
  initialPanelId,
  defaultAspect = '16:9',
  compact = false,
  onClipsChanged,
  onClose,
  onToast,
}) => {
  const [gflowStatus, setGflowStatus] = useState<GflowStatusResponse | null>(null);
  const [statusLoading, setStatusLoading] = useState(false);
  const [clips, setClips] = useState<AnimaticCloudClip[]>([]);
  const [timelineBeats, setTimelineBeats] = useState<AnimaticBeat[]>(beats || []);

  const [selectedPanelId, setSelectedPanelId] = useState<string>(initialPanelId || 'p1_1');
  const [selectedPage, setSelectedPage] = useState<number>(initialPage || 1);
  const [model, setModel] = useState<string>('veo-lite');
  const [duration, setDuration] = useState<4 | 6 | 8>(4);
  const [aspect, setAspect] = useState<'16:9' | '9:16'>(defaultAspect);
  const [motionPrompt, setMotionPrompt] = useState<string>(
    'Static locked tripod camera, zero camera pan, zero zoom, zero camera shake; preserve exact manga panel composition and character face; animate ONLY subtle natural secondary motion of hair, cape, flames, smoke, or tears.',
  );
  const [maxCredits, setMaxCredits] = useState<number>(30);

  const [quoteBusy, setQuoteBusy] = useState(false);
  const [spendBusy, setSpendBusy] = useState(false);
  const [quoteResult, setQuoteResult] = useState<BeatGflowVideoResponse | null>(null);
  const [errorResult, setErrorResult] = useState<{
    message: string;
    reconcileRequired?: boolean;
    operationId?: string | null;
    nextAction?: string | null;
  } | null>(null);
  const [previewClipUrl, setPreviewClipUrl] = useState<string | null>(null);

  const effectiveBeats = beats && beats.length > 0 ? beats : timelineBeats;

  const modelOptions: NormalizedModelOption[] = useMemo(() => {
    const raw = gflowStatus?.active_video_models;
    if (!raw || raw.length === 0) return FALLBACK_VIDEO_MODELS;
    const mapped = raw
      .map((item) => {
        if (typeof item === 'string') return { id: item, label: item };
        const id = item.alias || item.id || item.name || 'veo-lite';
        const label = item.label || item.name || id;
        return { id, label };
      })
      .filter((m) => Boolean(m.id));
    return mapped.length > 0 ? mapped : FALLBACK_VIDEO_MODELS;
  }, [gflowStatus?.active_video_models]);

  const loadData = useCallback(async () => {
    setStatusLoading(true);
    try {
      const [statusRes, clipsRes] = await Promise.all([
        studioApi.getGflowStatus().catch(() => null),
        studioApi.listAnimaticClips(project.id).catch(() => ({ project_id: project.id, clips: [] })),
      ]);
      if (statusRes) {
        setGflowStatus(statusRes);
        const firstModel = statusRes.active_video_models?.[0];
        if (firstModel) {
          const firstId = typeof firstModel === 'string' ? firstModel : firstModel.alias || firstModel.id;
          if (firstId) setModel((cur) => cur || firstId);
        }
      }
      const nextClips = clipsRes?.clips || [];
      setClips(nextClips);
      onClipsChanged?.(nextClips);
    } finally {
      setStatusLoading(false);
    }
  }, [onClipsChanged, project.id]);

  useEffect(() => {
    void loadData();
  }, [loadData]);

  // Load timeline beats if parent did not supply them (e.g. opened from ExportPublishModal)
  useEffect(() => {
    if (beats && beats.length > 0) {
      setTimelineBeats(beats);
      return;
    }
    let cancelled = false;
    void studioApi
      .getAnimaticTimeline(project.id, { language: project.active_language || undefined })
      .then((res) => {
        if (!cancelled && res.beats) setTimelineBeats(res.beats);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [beats, project.active_language, project.id]);

  // Sync selected beat from Reader or default to first beat
  useEffect(() => {
    if (initialPanelId) {
      setSelectedPanelId(initialPanelId);
      if (initialPage) setSelectedPage(initialPage);
      setQuoteResult(null);
      return;
    }
    if (!selectedPanelId && effectiveBeats.length > 0) {
      setSelectedPanelId(effectiveBeats[0].panel_id);
      setSelectedPage(effectiveBeats[0].page);
    }
  }, [effectiveBeats, initialPage, initialPanelId, selectedPanelId]);

  useEffect(() => {
    setAspect(defaultAspect);
  }, [defaultAspect]);

  const selectedBeat = useMemo(
    () => effectiveBeats.find((b) => b.panel_id === selectedPanelId) || effectiveBeats[0] || null,
    [effectiveBeats, selectedPanelId],
  );

  const clipsByPanel = useMemo(() => {
    const map: Record<string, AnimaticCloudClip> = {};
    for (const c of clips) map[c.panel_id] = c;
    return map;
  }, [clips]);

  const activeClip = selectedBeat ? clipsByPanel[selectedBeat.panel_id] || null : null;

  const handleRequestQuote = async () => {
    const pid = selectedBeat?.panel_id || selectedPanelId || 'p1_1';
    setQuoteBusy(true);
    setErrorResult(null);
    setQuoteResult(null);
    try {
      const res = await studioApi.runBeatGflowVideo(project.id, {
        page: selectedBeat?.page || selectedPage || 1,
        panel_id: pid,
        model,
        duration,
        aspect,
        prompt: motionPrompt.trim() || undefined,
        max_credits: Math.max(5, Math.min(200, Number(maxCredits) || 30)),
        confirm_spend: false,
      });
      setQuoteResult(res);
    } catch (e) {
      setErrorResult({
        message: e instanceof Error ? e.message : String(e),
      });
    } finally {
      setQuoteBusy(false);
    }
  };

  const handleConfirmSpend = async () => {
    const pid = selectedBeat?.panel_id || selectedPanelId;
    if (!pid || !quoteResult) return;
    setSpendBusy(true);
    setErrorResult(null);
    try {
      const res = await studioApi.runBeatGflowVideo(project.id, {
        page: selectedBeat?.page || selectedPage || 1,
        panel_id: pid,
        model: quoteResult.model || model,
        duration: quoteResult.duration || duration,
        aspect: (quoteResult.aspect as '16:9' | '9:16') || aspect,
        prompt: motionPrompt.trim() || undefined,
        max_credits: quoteResult.max_credits || maxCredits,
        confirm_spend: true,
      });
      if (res.reconcile_required) {
        setErrorResult({
          message:
            res.message ||
            res.error ||
            '云端任务已提交但状态需核对，系统已阻止自动重试以避免重复扣点！',
          reconcileRequired: true,
          operationId: res.operation_id,
          nextAction: res.next_action,
        });
        setQuoteResult(null);
        return;
      }
      if (res.clip_url) {
        onToast(`分格 ${pid} 云端 AI 动态镜头升级完成！导出 MP4 时将自动无缝融合。`, 'success');
        setPreviewClipUrl(res.clip_url);
      } else {
        onToast(res.message || `分格 ${pid} 云端动态镜头生成完成`, 'success');
      }
      setQuoteResult(null);
      await loadData();
    } catch (e) {
      setErrorResult({
        message: e instanceof Error ? e.message : String(e),
      });
      setQuoteResult(null);
    } finally {
      setSpendBusy(false);
    }
  };

  return (
    <div
      data-testid="gflow-upgrade-panel"
      className={`rounded-xl border border-studio-border bg-studio-surface/90 text-studio-text ${
        compact ? 'p-3 space-y-2.5' : 'p-3.5 space-y-3'
      }`}
    >
      {/* Header + gflow Auth & Credits Badge */}
      <div className="flex items-center justify-between gap-2 flex-wrap">
        <div className="flex items-center gap-2 min-w-0">
          <div className="w-6 h-6 rounded-lg bg-gradient-to-br from-sky-500 to-indigo-600 flex items-center justify-center text-white shrink-0">
            <Cloud className="w-3.5 h-3.5" />
          </div>
          <div className="min-w-0">
            <div className="text-xs font-semibold text-studio-text flex items-center gap-1.5 flex-wrap">
              <span>云端 AI 活画格升级 (gflow · 锁机防抖)</span>
              <span className="px-1.5 py-0.5 rounded-full studio-badge-emerald text-[9.5px] font-semibold">
                0 本地显存
              </span>
              <span className="px-1.5 py-0.5 rounded-full studio-badge-indigo text-[9.5px] font-semibold">
                单格精控 · 绝不批量误扣
              </span>
            </div>
          </div>
        </div>

        <div className="flex items-center gap-1.5 shrink-0">
          {gflowStatus ? (
            <>
              <span
                data-testid="gflow-auth-badge"
                className={`px-2 py-0.5 rounded-full text-[10.5px] font-semibold flex items-center gap-1 ${
                  gflowStatus.authenticated ? 'studio-badge-emerald' : 'studio-badge-amber'
                }`}
              >
                {gflowStatus.authenticated ? (
                  <CheckCircle2 className="w-3 h-3" />
                ) : (
                  <AlertTriangle className="w-3 h-3" />
                )}
                <span>
                  {gflowStatus.authenticated
                    ? `已登录${gflowStatus.profile ? ` (${gflowStatus.profile})` : ''}`
                    : gflowStatus.installed
                      ? '未登录 gflow'
                      : '未检测到 gflow'}
                </span>
              </span>
              {typeof gflowStatus.credits === 'number' && (
                <span
                  data-testid="gflow-credits-badge"
                  className="px-2 py-0.5 rounded-full studio-badge-amber text-[10.5px] font-mono font-semibold flex items-center gap-1"
                >
                  <Coins className="w-3 h-3" />
                  <span>{gflowStatus.credits} 点</span>
                </span>
              )}
            </>
          ) : statusLoading ? (
            <span className="text-[10.5px] text-studio-muted flex items-center gap-1">
              <Loader2 className="w-3 h-3 animate-spin" /> 检测 gflow…
            </span>
          ) : null}
          <button
            type="button"
            onClick={() => void loadData()}
            disabled={statusLoading}
            title="刷新 gflow 登录、点数与已升级片段"
            className="w-6 h-6 rounded-md bg-studio-panel hover:bg-studio-hover border border-studio-border flex items-center justify-center text-studio-secondary hover:text-studio-text"
          >
            <RefreshCw className={`w-3 h-3 ${statusLoading ? 'animate-spin' : ''}`} />
          </button>
          {onClose && (
            <button
              type="button"
              data-testid="reader-gflow-drawer-close"
              onClick={onClose}
              title="收起云端镜头升级抽屉"
              className="w-6 h-6 rounded-md bg-studio-panel hover:bg-studio-hover border border-studio-border flex items-center justify-center text-studio-muted hover:text-studio-text"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          )}
        </div>
      </div>

      {/* Upgraded Clips Strip */}
      {clips.length > 0 && (
        <div className="rounded-lg bg-studio-panel/80 border border-studio-border px-2.5 py-2 space-y-1.5">
          <div className="flex items-center justify-between text-[10.5px]">
            <span className="font-semibold text-studio-text flex items-center gap-1">
              <Sparkles className="w-3 h-3 studio-emerald-text" />
              <span>已就绪的云端 AI 动态镜头 ({clips.length})</span>
            </span>
            <span className="text-studio-muted">导出 MP4 时自动无缝切入对应镜位</span>
          </div>
          <div className="flex items-center gap-1.5 flex-wrap">
            {clips.map((c) => (
              <button
                key={c.panel_id}
                type="button"
                data-testid={`gflow-clip-chip-${c.panel_id}`}
                onClick={() => {
                  setSelectedPanelId(c.panel_id);
                  if (c.page) setSelectedPage(c.page);
                  setPreviewClipUrl(c.clip_url);
                }}
                className="h-6 px-2 rounded-full studio-badge-emerald text-[10.5px] font-semibold flex items-center gap-1 hover:opacity-90 transition"
              >
                <Play className="w-2.5 h-2.5 fill-current" />
                <span>
                  {c.panel_id} · AI动态镜头已就绪
                </span>
              </button>
            ))}
          </div>
        </div>
      )}

      {/* Single-Beat Upgrade Config Controls */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2 text-[11px]">
        <label className="space-y-1 sm:col-span-2">
          <span className="text-studio-muted font-medium block">选择 1 个高光分镜格</span>
          <select
            data-testid="gflow-beat-select"
            value={selectedBeat?.panel_id || selectedPanelId}
            onChange={(e) => {
              const pid = e.target.value;
              setSelectedPanelId(pid);
              const found = effectiveBeats.find((b) => b.panel_id === pid);
              if (found) setSelectedPage(found.page);
              setQuoteResult(null);
            }}
            className="studio-select w-full h-8 px-2 text-xs"
          >
            {effectiveBeats.length === 0 ? (
              <option value={selectedPanelId || 'p1_1'}>第 1 页 · p1_1</option>
            ) : (
              effectiveBeats.map((b) => (
                <option key={`${b.page}-${b.panel_id}`} value={b.panel_id}>
                  P{b.page} · {b.panel_id}
                  {clipsByPanel[b.panel_id] ? ' [AI动态镜头已就绪]' : ''}
                  {b.caption_text ? ` — ${b.caption_text.slice(0, 18)}` : ''}
                </option>
              ))
            )}
          </select>
        </label>

        <label className="space-y-1">
          <span className="text-studio-muted font-medium block">云端视频模型 (仅在役)</span>
          <select
            data-testid="gflow-model-select"
            value={model}
            onChange={(e) => {
              setModel(e.target.value);
              setQuoteResult(null);
            }}
            className="studio-select w-full h-8 px-2 text-xs"
          >
            {modelOptions.map((m) => (
              <option key={m.id} value={m.id}>
                {m.label}
              </option>
            ))}
          </select>
        </label>

        <div className="grid grid-cols-2 gap-1.5">
          <label className="space-y-1">
            <span className="text-studio-muted font-medium block">时长</span>
            <select
              data-testid="gflow-duration-select"
              value={duration}
              onChange={(e) => {
                setDuration(Number(e.target.value) as 4 | 6 | 8);
                setQuoteResult(null);
              }}
              className="studio-select w-full h-8 px-1.5 text-xs font-mono"
            >
              <option value={4}>4s</option>
              <option value={6}>6s</option>
              <option value={8}>8s</option>
            </select>
          </label>
          <label className="space-y-1">
            <span className="text-studio-muted font-medium block">扣点上限</span>
            <input
              type="number"
              data-testid="gflow-max-credits-input"
              min={5}
              max={200}
              step={5}
              value={maxCredits}
              onChange={(e) => {
                setMaxCredits(Math.max(5, Number(e.target.value) || 30));
                setQuoteResult(null);
              }}
              className="studio-input w-full h-8 px-2 text-xs font-mono"
            />
          </label>
        </div>
      </div>

      {/* Motion Prompt + Aspect + Step 1 Quote CTA */}
      <div className="flex items-center gap-2 flex-wrap">
        <div className="flex items-center bg-studio-panel p-0.5 rounded-lg border border-studio-border shrink-0">
          {(['16:9', '9:16'] as const).map((ar) => (
            <button
              key={ar}
              type="button"
              data-testid={`gflow-aspect-${ar}`}
              onClick={() => {
                setAspect(ar);
                setQuoteResult(null);
              }}
              className={`h-7 px-2 rounded-md text-[11px] font-mono font-semibold transition ${
                aspect === ar
                  ? 'bg-indigo-600 text-white'
                  : 'text-studio-secondary hover:text-studio-text'
              }`}
            >
              {ar}
            </button>
          ))}
        </div>

        <input
          type="text"
          data-testid="gflow-motion-prompt-input"
          value={motionPrompt}
          onChange={(e) => setMotionPrompt(e.target.value)}
          placeholder="锁机防抖动效提示词（已预设禁止缩放/摇晃，仅让发丝、披风、火焰自然流动）…"
          className="studio-input flex-1 min-w-[200px] h-8 px-2.5 text-xs"
        />

        <button
          type="button"
          data-testid="gflow-preview-quote-btn"
          disabled={quoteBusy || spendBusy}
          onClick={() => void handleRequestQuote()}
          className="h-8 px-3 rounded-lg studio-soft-indigo-btn text-xs font-semibold flex items-center gap-1.5 whitespace-nowrap disabled:opacity-50"
        >
          {quoteBusy ? (
            <Loader2 className="w-3.5 h-3.5 animate-spin" />
          ) : (
            <Clapperboard className="w-3.5 h-3.5" />
          )}
          <span>{quoteBusy ? '正在核对云端配额…' : '预览云端生成方案 (0点数)'}</span>
        </button>
      </div>

      {activeClip && (
        <div
          data-testid="gflow-beat-ready-badge"
          className="rounded-lg studio-badge-emerald px-2.5 py-1.5 text-[11px] flex items-center justify-between gap-2"
        >
          <span className="flex items-center gap-1.5 font-semibold">
            <CheckCircle2 className="w-3.5 h-3.5 shrink-0" />
            <span>
              当前分格 {activeClip.panel_id} · AI动态镜头已就绪（{activeClip.model || 'gflow'} · {activeClip.duration || duration}s）
            </span>
          </span>
          <button
            type="button"
            onClick={() => setPreviewClipUrl(activeClip.clip_url)}
            className="px-2 py-0.5 rounded bg-emerald-600 text-white text-[10.5px] font-semibold flex items-center gap-1 hover:bg-emerald-500 shrink-0"
          >
            <Play className="w-3 h-3 fill-current" />
            <span>预览镜头</span>
          </button>
        </div>
      )}

      {/* STRICT STEP 2: Single-Task Spend Confirmation Box */}
      {quoteResult && (
        <div
          data-testid="gflow-confirm-spend-box"
          className="rounded-xl border-2 border-amber-500/60 bg-studio-panel p-3 space-y-2.5 shadow-md"
        >
          <div className="flex items-start justify-between gap-2">
            <div className="flex items-center gap-2">
              <ShieldAlert className="w-4 h-4 studio-amber-text shrink-0" />
              <div>
                <div className="text-xs font-bold text-studio-text">
                  单任务扣点确认框 · 请核对后再执行云端生成
                </div>
                <div className="text-[10.5px] text-studio-muted">
                  严格单任务锁 (数量 = 1，不批量、不自动重试) · 云端执行占用 0 本地显存
                </div>
              </div>
            </div>
            <button
              type="button"
              data-testid="gflow-cancel-quote-btn"
              onClick={() => setQuoteResult(null)}
              className="p-1 rounded hover:bg-studio-surface text-studio-muted hover:text-studio-text"
              title="取消"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-[11px]">
            <div className="rounded-lg bg-studio-surface border border-studio-border p-2">
              <div className="text-[10px] text-studio-muted">目标分格 / 数量</div>
              <div className="font-mono font-bold text-studio-text mt-0.5">
                {selectedBeat?.panel_id || selectedPanelId} × 1
              </div>
            </div>
            <div className="rounded-lg bg-studio-surface border border-studio-border p-2">
              <div className="text-[10px] text-studio-muted">模型 / 时长 / 画幅</div>
              <div className="font-mono font-bold text-studio-text mt-0.5 truncate">
                {quoteResult.model || model} · {quoteResult.duration || duration}s · {quoteResult.aspect || aspect}
              </div>
            </div>
            <div className="rounded-lg bg-studio-surface border border-studio-border p-2">
              <div className="text-[10px] text-studio-muted">扣点安全上限</div>
              <div className="font-mono font-bold studio-amber-text mt-0.5">
                ≤ {quoteResult.max_credits ?? maxCredits} Credits
              </div>
            </div>
            <div className="rounded-lg bg-studio-surface border border-studio-border p-2">
              <div className="text-[10px] text-studio-muted">账号当前余额</div>
              <div className="font-mono font-bold studio-emerald-text mt-0.5">
                {typeof quoteResult.credits_balance === 'number'
                  ? `${quoteResult.credits_balance} Credits`
                  : typeof gflowStatus?.credits === 'number'
                    ? `${gflowStatus.credits} Credits`
                    : '未获取'}
              </div>
            </div>
          </div>

          <div className="rounded-lg studio-badge-amber px-2.5 py-1.5 text-[10.5px] leading-relaxed flex items-start gap-1.5">
            <ShieldCheck className="w-3.5 h-3.5 shrink-0 mt-0.5" />
            <span>
              防重复扣费保护已开启：系统强制全局单任务并发锁，单次仅生成 1 条视频；若网络中断且云端状态不确定，系统绝不自动重试，并将返回 Operation ID 供您安全核对。
            </span>
          </div>

          <div className="flex items-center justify-end gap-2">
            <button
              type="button"
              onClick={() => setQuoteResult(null)}
              className="h-8 px-3 rounded-lg bg-studio-surface hover:bg-studio-hover border border-studio-border text-xs font-medium text-studio-secondary"
            >
              取消返回
            </button>
            <button
              type="button"
              data-testid="gflow-confirm-spend-btn"
              disabled={spendBusy}
              onClick={() => void handleConfirmSpend()}
              className="h-8 px-3.5 rounded-lg bg-gradient-to-r from-amber-600 to-rose-600 hover:from-amber-500 hover:to-rose-500 text-white text-xs font-semibold flex items-center gap-1.5 shadow-sm disabled:opacity-50"
            >
              {spendBusy ? (
                <Loader2 className="w-3.5 h-3.5 animate-spin" />
              ) : (
                <Film className="w-3.5 h-3.5" />
              )}
              <span>{spendBusy ? '云端渲染中（0 本地显存）…' : '确认扣点并生成 1 条动态镜头'}</span>
            </button>
          </div>
        </div>
      )}

      {/* Error / Reconcile Required Banner */}
      {errorResult && (
        <div
          data-testid="gflow-error-banner"
          className="rounded-lg studio-error-banner px-3 py-2 text-[11px] space-y-1"
        >
          <div className="font-semibold flex items-center gap-1.5">
            <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
            <span>
              {errorResult.reconcileRequired
                ? '已阻止自动重试 — 请核对云端任务状态'
                : '云端动态镜头请求未完成'}
            </span>
          </div>
          <div className="opacity-95 leading-relaxed">{errorResult.message}</div>
          {errorResult.operationId && (
            <div className="font-mono text-[10.5px] opacity-90">
              Operation ID: {errorResult.operationId}
              {errorResult.nextAction ? ` · 建议操作: ${errorResult.nextAction}` : ''}
            </div>
          )}
        </div>
      )}

      {/* Inline Preview Player for Upgraded Cloud Clip */}
      {previewClipUrl && (
        <div className="rounded-xl bg-black/90 border border-studio-borderStrong overflow-hidden">
          <div className="px-2.5 py-1.5 bg-studio-panel/95 border-b border-studio-border flex items-center justify-between text-[11px]">
            <span className="font-medium text-studio-text flex items-center gap-1.5">
              <Film className="w-3.5 h-3.5 studio-emerald-text" />
              <span>云端 AI 动态镜头预览</span>
            </span>
            <button
              type="button"
              onClick={() => setPreviewClipUrl(null)}
              className="text-studio-muted hover:text-studio-text"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
          <video
            src={previewClipUrl}
            controls
            playsInline
            className="w-full max-h-56 bg-black"
          />
        </div>
      )}
    </div>
  );
};
