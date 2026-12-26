import React from 'react';
import { Check, ChevronRight, Layers } from 'lucide-react';
import type { PipelineStepId, PipelineStepItem, StudioMode } from '../../types/studio';

interface PipelineStepperBarProps {
  steps: PipelineStepItem[];
  activeStep: PipelineStepId;
  studioMode: StudioMode;
  overallDone: number;
  totalSteps: number;
  onSelectStep: (step: PipelineStepId) => void;
  onSwitchToCanvas: () => void;
}

export interface EasyJourneyStepMeta {
  id: PipelineStepId;
  index: number;
  title: string;
  shortTitle: string;
  subtitle: string;
  mappedIds: PipelineStepId[];
}

export const EASY_5STEP_JOURNEY: EasyJourneyStepMeta[] = [
  {
    id: 'source',
    index: 1,
    title: '导入小说 / 设定风格',
    shortTitle: '导入与画风',
    subtitle: '粘贴小说或上传文档，挑选商业漫画画风预设，无需调参数',
    mappedIds: ['source'],
  },
  {
    id: 'bible',
    index: 2,
    title: '确认角色 (抗漂移体检)',
    shortTitle: '角色抗漂移',
    subtitle: 'AI 提取角色与场景，自动排查易画崩的微细设定并生成参考图',
    mappedIds: ['bible'],
  },
  {
    id: 'storyboard',
    index: 3,
    title: '预览分镜节奏',
    shortTitle: '分镜节奏',
    subtitle: '预览每页分格构图、对白台词与黄金页数节奏，随时增改',
    mappedIds: ['storyboard', 'prompts'],
  },
  {
    id: 'panels',
    index: 4,
    title: '出图与 AI 质检',
    shortTitle: '出图质检',
    subtitle: '批量生图并自动运行面部/全身/服饰/光影四维质检，一键定向修复',
    mappedIds: ['panels'],
  },
  {
    id: 'qa_export',
    index: 5,
    title: '气泡与多格式发布',
    shortTitle: '气泡发布',
    subtitle: '一键切换商用漫画字体、画布微调气泡，导出高清 PDF / 条漫长图 / CBZ',
    mappedIds: ['postprocess', 'qa_export'],
  },
];

export const PipelineStepperBar: React.FC<PipelineStepperBarProps> = ({
  steps,
  activeStep,
  studioMode,
  overallDone,
  totalSteps,
  onSelectStep,
  onSwitchToCanvas,
}) => {
  if (studioMode === 'easy') {
    const stepMap = Object.fromEntries(steps.map((s) => [s.id, s]));
    const easyDoneCount = EASY_5STEP_JOURNEY.filter((es) => {
      const target = stepMap[es.id];
      return target?.status === 'done';
    }).length;

    return (
      <div
        data-testid="easy-5step-stepper"
        className="h-13 xl:h-14 px-2.5 xl:px-4 border-b border-studio-border bg-studio-panel/95 flex items-center gap-2 shrink-0 overflow-hidden"
      >
        <div
          data-testid="pipeline-stepper-bar"
          className="flex-1 min-w-0 flex items-center gap-1.5 overflow-x-auto studio-scroll py-1"
        >
          {EASY_5STEP_JOURNEY.map((es, idx) => {
            const isActive = es.mappedIds.includes(activeStep);
            const backendStep = stepMap[es.id];
            const isDone = backendStep?.status === 'done';
            const isPartial = backendStep?.status === 'partial';
            return (
              <React.Fragment key={es.id}>
                <button
                  type="button"
                  data-testid={`easy-step-btn-${es.index}`}
                  onClick={() => onSelectStep(es.id)}
                  title={`${es.index}. ${es.title} — ${es.subtitle}`}
                  className={`h-9 px-2.5 xl:px-3 rounded-xl border flex items-center gap-2 shrink-0 whitespace-nowrap transition ${
                    isActive
                      ? 'bg-emerald-600/15 border-emerald-500 shadow-sm ring-1 ring-emerald-500/35 text-studio-text'
                      : isDone
                        ? 'bg-studio-surface/80 border-emerald-500/35 hover:bg-studio-hover text-studio-text'
                        : 'bg-studio-surface/50 border-studio-border hover:bg-studio-hover text-studio-secondary hover:text-studio-text'
                  }`}
                >
                  <span
                    className={`w-5 h-5 rounded-full flex items-center justify-center text-[10.5px] font-bold shrink-0 ${
                      isDone
                        ? 'bg-emerald-500 text-white'
                        : isActive
                          ? 'bg-emerald-600 text-white ring-2 ring-emerald-400/45'
                          : isPartial
                            ? 'bg-amber-500/20 text-amber-500 border border-amber-500/50'
                            : 'bg-studio-panel border border-studio-borderStrong text-studio-muted'
                    }`}
                  >
                    {isDone ? <Check className="w-3 h-3" /> : es.index}
                  </span>
                  <div className="flex flex-col items-start leading-tight">
                    <span
                      className={`text-[11px] xl:text-[11.5px] font-semibold ${
                        isActive ? 'studio-emerald-text' : 'text-studio-text'
                      }`}
                    >
                      <span className="hidden 2xl:inline">{es.title}</span>
                      <span className="2xl:hidden">{es.shortTitle}</span>
                    </span>
                    {backendStep?.metrics_label && (
                      <span className="hidden 2xl:inline text-[9.5px] font-mono text-studio-muted">
                        {backendStep.metrics_label}
                      </span>
                    )}
                  </div>
                </button>
                {idx < EASY_5STEP_JOURNEY.length - 1 && (
                  <ChevronRight className="w-3.5 h-3.5 text-studio-muted/50 shrink-0 hidden lg:block" />
                )}
              </React.Fragment>
            );
          })}
        </div>

        <div className="flex items-center gap-2 pl-2 border-l border-studio-border shrink-0">
          <span className="hidden 2xl:inline text-[11px] font-mono text-studio-muted whitespace-nowrap">
            进度 {easyDoneCount}/5
          </span>
          <button
            type="button"
            data-testid="pipeline-goto-canvas-btn"
            onClick={onSwitchToCanvas}
            className="h-8 px-2.5 rounded-lg studio-soft-indigo-btn text-[11.5px] font-medium flex items-center gap-1.5 whitespace-nowrap shrink-0"
          >
            <Layers className="w-3.5 h-3.5" />
            <span>前往画布</span>
          </button>
        </div>
      </div>
    );
  }

  return (
    <div
      data-testid="pipeline-stepper-bar"
      className="h-12 xl:h-14 px-2.5 xl:px-4 border-b border-studio-border bg-studio-panel/95 flex items-center gap-1.5 xl:gap-2 shrink-0 overflow-hidden"
    >
      {/* 7-Step Compact Responsive Progress Rail — ALL 7 steps visible without clipping even at 1180x760! */}
      <div className="flex-1 min-w-0 flex items-center gap-1 overflow-x-auto studio-scroll py-1">
        {steps.map((step, idx) => {
          const isActive = step.id === activeStep;
          const isDone = step.status === 'done';
          const isPartial = step.status === 'partial';
          return (
            <React.Fragment key={step.id}>
              <button
                type="button"
                data-testid={`pipeline-step-btn-${step.id}`}
                onClick={() => onSelectStep(step.id)}
                title={`${step.index}. ${step.full_title} (${step.metrics_label}) — ${step.subtitle}`}
                className={`h-8 xl:h-9 px-2 xl:px-2.5 rounded-lg border flex items-center gap-1.5 xl:gap-2 shrink-0 whitespace-nowrap transition ${
                  isActive
                    ? 'bg-indigo-600/20 border-indigo-500 shadow-sm ring-1 ring-indigo-500/40 text-studio-text'
                    : isDone
                      ? 'bg-studio-surface/75 border-emerald-500/35 hover:bg-studio-hover text-studio-text'
                      : 'bg-studio-surface/50 border-studio-border hover:bg-studio-hover text-studio-secondary hover:text-studio-text'
                }`}
              >
                <span
                  className={`w-4 h-4 xl:w-5 xl:h-5 rounded-full flex items-center justify-center text-[10px] xl:text-[10.5px] font-bold shrink-0 ${
                    isDone && isActive
                      ? 'bg-indigo-600 text-white ring-2 ring-indigo-400/50'
                      : isDone
                        ? 'bg-emerald-500 text-white'
                        : isActive
                          ? 'bg-indigo-600 text-white ring-2 ring-indigo-400/50'
                          : isPartial
                            ? 'bg-amber-500/20 text-amber-600 dark:text-amber-400 border border-amber-500/50'
                            : 'bg-studio-panel border border-studio-borderStrong text-studio-muted'
                  }`}
                >
                  {isDone ? <Check className="w-2.5 h-2.5 xl:w-3 xl:h-3" /> : step.index}
                </span>
                <div className="flex flex-col items-start leading-tight">
                  <span className={`text-[11px] xl:text-[11.5px] font-semibold ${isActive ? 'studio-accent-text' : 'text-studio-text'}`}>
                    {step.title}
                  </span>
                  <span className="hidden xl:inline text-[9.5px] font-mono text-studio-muted">{step.metrics_label}</span>
                </div>
              </button>
              {idx < steps.length - 1 && (
                <ChevronRight className="w-3 h-3 text-studio-muted/55 shrink-0 hidden 2xl:block" />
              )}
            </React.Fragment>
          );
        })}
      </div>

      {/* Right Summary & Go-to-Canvas Shortcut */}
      <div className="flex items-center gap-1.5 xl:gap-2 pl-1.5 xl:pl-2 border-l border-studio-border shrink-0">
        <span className="hidden 2xl:inline text-[11px] font-mono text-studio-muted whitespace-nowrap">
          已完成 {overallDone}/{totalSteps} 步
        </span>
        <button
          type="button"
          data-testid="pipeline-goto-canvas-btn"
          onClick={onSwitchToCanvas}
          className="h-8 px-2 xl:px-2.5 rounded-lg studio-soft-indigo-btn text-[11.5px] xl:text-xs font-medium flex items-center gap-1 xl:gap-1.5 whitespace-nowrap shrink-0"
        >
          <Layers className="w-3.5 h-3.5" />
          <span className="hidden xl:inline">前往画布精修</span>
          <span className="xl:hidden">前往画布</span>
        </button>
      </div>
    </div>
  );
};
