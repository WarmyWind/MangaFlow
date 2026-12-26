import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowLeft,
  ArrowRight,
  FolderPlus,
  Layers,
  RefreshCw,
  Sparkles,
} from 'lucide-react';
import { studioApi } from '../../api/client';
import { EASY_5STEP_JOURNEY, PipelineStepperBar } from './PipelineStepperBar';
import { StepBibleStudio, StepSourceSetup } from './StepSourceAndBible';
import { StepPromptsStudio, StepStoryboardStudio } from './StepStoryboardAndPrompts';
import {
  StepPanelsStudio,
  StepPostprocessStudio,
  StepQaExportStudio,
} from './StepPanelsPostprocessQa';
import type {
  BackendCapabilities,
  InpaintTarget,
  PipelineStatusPayload,
  PipelineStepId,
  ProStylePreset,
  StudioFontItem,
  StudioMode,
  StylePreset,
  VisualQaRepairComparison,
  WorkspaceSource,
} from '../../types/studio';

const PRO_STEP_ORDER: PipelineStepId[] = [
  'source',
  'bible',
  'storyboard',
  'prompts',
  'panels',
  'postprocess',
  'qa_export',
];

const EASY_STEP_ORDER: PipelineStepId[] = [
  'source',
  'bible',
  'storyboard',
  'panels',
  'qa_export',
];

interface PipelineWorkspaceProps {
  projectId: string | null;
  studioMode: StudioMode;
  refreshToken: number;
  initialStep?: PipelineStepId;
  onStepChange?: (step: PipelineStepId) => void;
  backends: BackendCapabilities | null;
  styles: StylePreset[];
  proPresets?: ProStylePreset[];
  fonts?: StudioFontItem[];
  defaultFonts?: { speech_font: string; narration_font: string; sfx_font: string };
  workspaceSources: { novels: WorkspaceSource[]; comics: WorkspaceSource[] };
  onSwitchToCanvas: (page?: number, panelId?: string) => void;
  onOpenInpaintTarget: (t: InpaintTarget) => void;
  onShowRepairComparison?: (cmp: VisualQaRepairComparison) => void;
  onOpenExportModal?: () => void;
  onJobStarted: (jobId: string) => void;
  onOpenProgress: () => void;
  onCreateNewProject: () => void;
  onProjectMutated: () => Promise<void>;
  onRefreshBackends?: () => Promise<void> | void;
  onOpenLoraHub?: (ctx?: { architecture?: string; stylePreset?: string }) => void;
  onOpenCharacterTemplates?: (selectTemplateId?: string) => void;
  onToast: (msg: string, kind?: 'info' | 'success' | 'error') => void;
}

export const PipelineWorkspace: React.FC<PipelineWorkspaceProps> = ({
  projectId,
  studioMode,
  refreshToken,
  initialStep = 'source',
  onStepChange,
  backends,
  styles,
  proPresets = [],
  fonts = [],
  defaultFonts,
  workspaceSources,
  onSwitchToCanvas,
  onOpenInpaintTarget,
  onShowRepairComparison,
  onOpenExportModal,
  onJobStarted,
  onOpenProgress,
  onCreateNewProject,
  onProjectMutated,
  onRefreshBackends,
  onOpenLoraHub,
  onOpenCharacterTemplates,
  onToast,
}) => {
  const [status, setStatus] = useState<PipelineStatusPayload | null>(null);
  const [loading, setLoading] = useState(false);
  const [activeStep, setActiveStepState] = useState<PipelineStepId>(initialStep);
  const [errorMsg, setErrorMsg] = useState('');

  const isEasy = studioMode === 'easy';
  const stepOrder = isEasy ? EASY_STEP_ORDER : PRO_STEP_ORDER;

  const setActiveStep = useCallback(
    (step: PipelineStepId) => {
      setActiveStepState(step);
      onStepChange?.(step);
    },
    [onStepChange],
  );

  // If user switches into Easy Mode while on Pro-only steps (prompts / postprocess), map gracefully!
  useEffect(() => {
    if (!isEasy) return;
    if (activeStep === 'prompts') setActiveStep('storyboard');
    else if (activeStep === 'postprocess') setActiveStep('qa_export');
  }, [isEasy, activeStep, setActiveStep]);

  const requestSeqRef = useRef(0);
  const latestProjectIdRef = useRef<string | null>(projectId);
  latestProjectIdRef.current = projectId;

  const loadStatus = useCallback(
    async (pid: string, autoPickStep = false) => {
      const reqSeq = ++requestSeqRef.current;
      setLoading(true);
      setErrorMsg('');
      try {
        const res = await studioApi.getPipelineStatus(pid);
        if (reqSeq !== requestSeqRef.current || latestProjectIdRef.current !== pid) {
          return;
        }
        setStatus(res);
        if (autoPickStep && res.recommended_next_step) {
          setActiveStep(res.recommended_next_step);
        }
      } catch (e) {
        if (reqSeq !== requestSeqRef.current || latestProjectIdRef.current !== pid) {
          return;
        }
        setErrorMsg(e instanceof Error ? e.message : String(e));
      } finally {
        if (reqSeq === requestSeqRef.current) {
          setLoading(false);
        }
      }
    },
    [setActiveStep],
  );

  useEffect(() => {
    if (!projectId) {
      requestSeqRef.current += 1;
      setStatus(null);
      setErrorMsg('');
      return;
    }
    setStatus((prev) => (prev && prev.project_id !== projectId ? null : prev));
    void loadStatus(projectId, false);
  }, [projectId, refreshToken, loadStatus]);

  const handleRefreshAndSync = useCallback(async () => {
    if (!projectId) return;
    await loadStatus(projectId, false);
    await onProjectMutated();
  }, [projectId, loadStatus, onProjectMutated]);

  if (!projectId) {
    return (
      <div
        data-testid="pipeline-workspace-empty"
        className="flex-1 min-w-0 flex flex-col items-center justify-center p-8 studio-dot-grid text-center"
      >
        <div className="max-w-md rounded-2xl bg-studio-panel border border-studio-borderStrong p-8 shadow-float space-y-4">
          <div className="w-12 h-12 rounded-2xl studio-badge-indigo mx-auto flex items-center justify-center">
            <Sparkles className="w-6 h-6" />
          </div>
          <h2 className="text-base font-semibold text-studio-text">
            {isEasy ? '5 步新手向导式漫画创作' : '7 步拆分式漫画创作工作台'}
          </h2>
          <p className="text-xs text-studio-muted leading-relaxed">
            {isEasy
              ? '只需 5 步轻松画漫画：导入小说选画风 → 确认角色抗漂移 → 预览分镜节奏 → 实时出图自动质检 → 气泡微调与 PDF/条漫发布！'
              : '将漫画创作拆分为「素材设定 → 角色/场景设定集 → 分镜版面 → 双语提示词 → 逐格绘制 → 嵌字网点 → 质检导出」7 个可独立执行与微调的专业阶段。'}
          </p>
          <button
            type="button"
            onClick={onCreateNewProject}
            className="h-9 px-4 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-semibold inline-flex items-center gap-1.5 shadow-sm"
          >
            <FolderPlus className="w-4 h-4" />
            <span>{isEasy ? '新建我的漫画作品' : '新建分步创作项目'}</span>
          </button>
        </div>
      </div>
    );
  }

  const curStepIdx = Math.max(0, stepOrder.indexOf(activeStep));
  const curStepMeta = status?.steps.find((s) => s.id === activeStep);
  const easyStepMeta = EASY_5STEP_JOURNEY.find((es) => es.mappedIds.includes(activeStep)) || EASY_5STEP_JOURNEY[0];

  const displayBadge = isEasy
    ? `第 ${easyStepMeta.index} / 5 步`
    : `STEP ${curStepMeta?.index ?? curStepIdx + 1} / 7`;
  const displayTitle = isEasy ? easyStepMeta.title : curStepMeta?.full_title || '';
  const displaySubtitle = isEasy ? easyStepMeta.subtitle : curStepMeta?.subtitle || '';

  return (
    <div data-testid="pipeline-workspace" className="flex-1 min-w-0 flex flex-col overflow-hidden bg-studio-app">
      {status && (
        <PipelineStepperBar
          steps={status.steps}
          activeStep={activeStep}
          studioMode={studioMode}
          overallDone={status.overall_steps_done}
          totalSteps={status.total_steps}
          onSelectStep={setActiveStep}
          onSwitchToCanvas={() => onSwitchToCanvas()}
        />
      )}

      {/* Main Scrollable Step Content */}
      <div className="flex-1 min-h-0 overflow-y-auto studio-scroll p-4 lg:p-5">
        <div className="max-w-[1440px] mx-auto space-y-4">
          {/* Step Header */}
          {status && (
            <div className="flex items-center justify-between gap-3 flex-wrap pb-2 border-b border-studio-border">
              <div>
                <div className="flex items-center gap-2">
                  <span
                    className={`px-2 py-0.5 rounded text-[11px] font-mono font-semibold ${
                      isEasy ? 'studio-badge-emerald' : 'studio-badge-indigo'
                    }`}
                  >
                    {displayBadge}
                  </span>
                  <h2 className="text-base font-semibold text-studio-text">{displayTitle}</h2>
                </div>
                <p className="text-xs text-studio-muted mt-0.5">{displaySubtitle}</p>
              </div>

              <div className="flex items-center gap-1.5 shrink-0">
                <button
                  type="button"
                  title="刷新流程状态"
                  onClick={() => void handleRefreshAndSync()}
                  className="h-8 px-2.5 rounded-lg bg-studio-panel hover:bg-studio-hover border border-studio-border text-xs text-studio-secondary hover:text-studio-text flex items-center gap-1"
                >
                  <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
                  <span className="hidden sm:inline">刷新</span>
                </button>
                <button
                  type="button"
                  disabled={curStepIdx <= 0}
                  onClick={() => setActiveStep(stepOrder[Math.max(0, curStepIdx - 1)])}
                  className="h-8 px-2.5 rounded-lg bg-studio-panel hover:bg-studio-hover border border-studio-border text-xs text-studio-secondary hover:text-studio-text disabled:opacity-35 flex items-center gap-1"
                >
                  <ArrowLeft className="w-3.5 h-3.5" />
                  <span>上一步</span>
                </button>
                <button
                  type="button"
                  disabled={curStepIdx >= stepOrder.length - 1}
                  onClick={() => setActiveStep(stepOrder[Math.min(stepOrder.length - 1, curStepIdx + 1)])}
                  className="h-8 px-2.5 rounded-lg bg-studio-panel hover:bg-studio-hover border border-studio-border text-xs text-studio-text disabled:opacity-35 flex items-center gap-1"
                >
                  <span>下一步</span>
                  <ArrowRight className="w-3.5 h-3.5" />
                </button>
              </div>
            </div>
          )}

          {/* Friendly Chinese Error Recovery Card (NEVER stuck on infinite loading spinner! P0 #1) */}
          {errorMsg && !status ? (
            <div
              data-testid="pipeline-error-card"
              className="max-w-lg mx-auto my-12 rounded-2xl bg-studio-panel border border-rose-500/35 p-6 text-center shadow-float space-y-3"
            >
              <div className="w-11 h-11 rounded-2xl studio-badge-rose mx-auto flex items-center justify-center">
                <AlertTriangle className="w-5 h-5" />
              </div>
              <h3 className="text-sm font-semibold text-studio-text">加载流程工作台时遇到格式兼容问题</h3>
              <p className="text-xs text-studio-secondary leading-relaxed">
                当前工程配置可能缺少部分历史字段，请点击重试重新读取，或先返回可视化画布继续编辑。
              </p>
              <div className="rounded-lg bg-studio-surface border border-studio-border px-3 py-2 text-[10.5px] font-mono text-studio-muted text-left break-all max-h-24 overflow-y-auto studio-scroll">
                {errorMsg.slice(0, 260)}
              </div>
              <div className="flex items-center justify-center gap-2 pt-1">
                <button
                  type="button"
                  data-testid="pipeline-error-retry-btn"
                  onClick={() => void loadStatus(projectId, false)}
                  className="h-8 px-3.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-semibold flex items-center gap-1.5"
                >
                  <RefreshCw className="w-3.5 h-3.5" />
                  <span>重试加载</span>
                </button>
                <button
                  type="button"
                  onClick={() => onSwitchToCanvas()}
                  className="h-8 px-3.5 rounded-lg bg-studio-surface hover:bg-studio-hover border border-studio-border text-xs font-medium text-studio-text flex items-center gap-1.5"
                >
                  <Layers className="w-3.5 h-3.5" />
                  <span>返回画布模式</span>
                </button>
              </div>
            </div>
          ) : (
            <>
              {errorMsg && <div className="p-3 rounded-xl studio-error-banner text-xs">{errorMsg}</div>}

              {!status ? (
                <div data-testid="pipeline-loading-skeleton" className="space-y-4 py-2">
                  <div className="h-10 rounded-xl studio-skeleton w-2/3" />
                  <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
                    <div className="xl:col-span-5 h-72 rounded-xl studio-skeleton" />
                    <div className="xl:col-span-7 h-72 rounded-xl studio-skeleton" />
                  </div>
                </div>
              ) : activeStep === 'source' ? (
                <StepSourceSetup
                  status={status}
                  studioMode={studioMode}
                  backends={backends}
                  styles={styles}
                  proPresets={proPresets}
                  workspaceSources={workspaceSources}
                  onRefresh={handleRefreshAndSync}
                  onRefreshBackends={onRefreshBackends}
                  onOpenLoraHub={onOpenLoraHub}
                  onNextStep={() => setActiveStep('bible')}
                  onCreateNewProject={onCreateNewProject}
                  onToast={onToast}
                />
              ) : activeStep === 'bible' ? (
                <StepBibleStudio
                  status={status}
                  studioMode={studioMode}
                  backends={backends}
                  onRefresh={handleRefreshAndSync}
                  onOpenInpaintTarget={onOpenInpaintTarget}
                  onOpenLoraHub={onOpenLoraHub}
                  onOpenCharacterTemplates={onOpenCharacterTemplates}
                  onNextStep={() => setActiveStep('storyboard')}
                  onToast={onToast}
                />
              ) : activeStep === 'storyboard' ? (
                <StepStoryboardStudio
                  status={status}
                  studioMode={studioMode}
                  onRefresh={handleRefreshAndSync}
                  onNextStep={() => setActiveStep(isEasy ? 'panels' : 'prompts')}
                  onToast={onToast}
                />
              ) : activeStep === 'prompts' ? (
                <StepPromptsStudio
                  status={status}
                  onRefresh={handleRefreshAndSync}
                  onNextStep={() => setActiveStep('panels')}
                  onToast={onToast}
                />
              ) : activeStep === 'panels' ? (
                <StepPanelsStudio
                  status={status}
                  studioMode={studioMode}
                  onRefresh={handleRefreshAndSync}
                  onJobStarted={onJobStarted}
                  onOpenProgress={onOpenProgress}
                  onOpenInpaintTarget={onOpenInpaintTarget}
                  onOpenPanelInCanvas={(pg, pid) => onSwitchToCanvas(pg, pid)}
                  onShowRepairComparison={onShowRepairComparison}
                  onNextStep={() => setActiveStep(isEasy ? 'qa_export' : 'postprocess')}
                  onToast={onToast}
                />
              ) : activeStep === 'postprocess' ? (
                <StepPostprocessStudio
                  status={status}
                  backends={backends}
                  fonts={fonts}
                  defaultFonts={defaultFonts}
                  onRefresh={handleRefreshAndSync}
                  onSwitchToCanvasPage={(pg) => onSwitchToCanvas(pg)}
                  onNextStep={() => setActiveStep('qa_export')}
                  onToast={onToast}
                />
              ) : (
                <StepQaExportStudio
                  status={status}
                  studioMode={studioMode}
                  onRefresh={handleRefreshAndSync}
                  onJumpToStep={setActiveStep}
                  onOpenInpaintTarget={onOpenInpaintTarget}
                  onSwitchToCanvas={(pg) => onSwitchToCanvas(pg)}
                  onOpenExportModal={onOpenExportModal}
                  onToast={onToast}
                />
              )}
            </>
          )}
        </div>
      </div>
    </div>
  );
};
