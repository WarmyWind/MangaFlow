import React from 'react';
import {
  Activity,
  BookOpen,
  Cloud,
  Film,
  GitBranch,
  Hand,
  HelpCircle,
  ImagePlus,
  Layers,
  MessageCircle,
  MessageSquareDashed,
  MousePointer2,
  Paintbrush,
  Pin,
  Sparkles,
  Square,
  Terminal,
  Type,
  Zap,
} from 'lucide-react';
import type { BubbleKind, StudioMode, StudioTool, WorkspaceMode } from '../types/studio';

interface LeftToolRailProps {
  activeTool: StudioTool;
  workspaceMode: WorkspaceMode;
  studioMode: StudioMode;
  pagesDrawerOpen: boolean;
  pinboardOpen?: boolean;
  onSelectTool: (tool: StudioTool) => void;
  onToggleWorkspaceMode: () => void;
  onAddBubble: (kind: BubbleKind) => void;
  onOpenInpaint: () => void;
  onOpenStandaloneInpaint: () => void;
  onTogglePagesDrawer: () => void;
  onOpenReader?: () => void;
  onOpenFilmstripWall?: () => void;
  onTogglePinboard?: () => void;
  onOpenWizard: () => void;
  onOpenProgress: () => void;
  onOpenAiBridge: () => void;
  onOpenShortcuts: () => void;
}

const BUBBLE_QUICK_ACTIONS: { kind: BubbleKind; label: string; icon: React.ReactNode }[] = [
  { kind: 'speech', label: '添加对白气泡', icon: <MessageCircle className="w-4 h-4" /> },
  { kind: 'shout', label: '添加呐喊尖刺气泡', icon: <Zap className="w-4 h-4" /> },
  { kind: 'thought', label: '添加内心云朵气泡', icon: <Cloud className="w-4 h-4" /> },
  { kind: 'whisper', label: '添加低语虚线气泡', icon: <MessageSquareDashed className="w-4 h-4" /> },
  { kind: 'narration', label: '添加旁白方框', icon: <Square className="w-4 h-4" /> },
  { kind: 'sfx', label: '添加拟声词', icon: <Type className="w-4 h-4" /> },
];

export const LeftToolRail: React.FC<LeftToolRailProps> = ({
  activeTool,
  workspaceMode,
  studioMode,
  pagesDrawerOpen,
  pinboardOpen = false,
  onSelectTool,
  onToggleWorkspaceMode,
  onAddBubble,
  onOpenInpaint,
  onOpenStandaloneInpaint,
  onTogglePagesDrawer,
  onOpenReader,
  onOpenFilmstripWall,
  onTogglePinboard,
  onOpenWizard,
  onOpenProgress,
  onOpenAiBridge,
  onOpenShortcuts,
}) => {
  const railBtn = (active: boolean) =>
    `w-9 h-9 rounded-lg flex items-center justify-center transition-all duration-150 active:scale-[0.94] ${
      active
        ? 'bg-indigo-600 text-white shadow-md shadow-indigo-500/35 ring-1 ring-white/20'
        : 'text-studio-secondary hover:text-studio-text hover:bg-studio-surface'
    }`;

  const inPipeline = workspaceMode === 'pipeline';

  return (
    <aside
      data-testid="left-tool-rail"
      className="w-12 shrink-0 spatial-glass border-r border-studio-border flex flex-col items-center py-2.5 gap-1 z-20"
    >
      {inPipeline ? (
        <>
          <button
            type="button"
            data-testid="rail-pipeline-btn"
            title="当前处于 7 步分步工作流工作台（点击切回画布模式）"
            onClick={onToggleWorkspaceMode}
            className={railBtn(true)}
          >
            <GitBranch className="w-4 h-4" />
          </button>

          <button
            type="button"
            title="切换到可视化漫画画布"
            onClick={onToggleWorkspaceMode}
            className={railBtn(false)}
          >
            <Layers className="w-4 h-4" />
          </button>

          <div className="w-6 h-px bg-studio-border my-1.5" />

          <button
            type="button"
            data-testid="rail-standalone-inpaint-btn"
            title="独立单图局部修图（支持上传本地图像与自定义模型/LoRA）"
            onClick={onOpenStandaloneInpaint}
            className="w-9 h-9 rounded-lg flex items-center justify-center studio-rose-text hover:bg-rose-500/12 transition"
          >
            <ImagePlus className="w-4 h-4" />
          </button>

          <button
            type="button"
            title="一键生成漫画向导"
            onClick={onOpenWizard}
            className="w-9 h-9 rounded-lg flex items-center justify-center text-indigo-400 hover:text-indigo-300 hover:bg-indigo-500/15 transition"
          >
            <Sparkles className="w-4 h-4" />
          </button>

          <button
            type="button"
            title="实时逐页绘制进度"
            onClick={onOpenProgress}
            className="w-9 h-9 rounded-lg flex items-center justify-center text-studio-secondary hover:text-studio-text hover:bg-studio-surface transition"
          >
            <Activity className="w-4 h-4" />
          </button>
        </>
      ) : (
        <>
          <button
            type="button"
            title="选择 / 编辑工具 (S)"
            onClick={() => onSelectTool('select')}
            className={railBtn(activeTool === 'select')}
          >
            <MousePointer2 className="w-4 h-4" />
          </button>

          <button
            type="button"
            title="平移画布 (H / 按住 Space 拖拽)"
            onClick={() => onSelectTool('pan')}
            className={railBtn(activeTool === 'pan')}
          >
            <Hand className="w-4 h-4" />
          </button>

          <button
            type="button"
            data-testid="rail-inpaint-btn"
            title="局部修图当前分格 (I)"
            onClick={onOpenInpaint}
            className={railBtn(activeTool === 'inpaint')}
          >
            <Paintbrush className="w-4 h-4" />
          </button>

          <button
            type="button"
            data-testid="rail-standalone-inpaint-btn"
            title="独立单图局部修图（支持上传本地图像与自定义模型/LoRA）"
            onClick={onOpenStandaloneInpaint}
            className="w-9 h-9 rounded-lg flex items-center justify-center studio-rose-text hover:bg-rose-500/12 transition"
          >
            <ImagePlus className="w-4 h-4" />
          </button>

          <button
            type="button"
            data-testid="rail-pipeline-btn"
            title="切换 7 步分步工作流工作台"
            onClick={onToggleWorkspaceMode}
            className={railBtn(false)}
          >
            <GitBranch className="w-4 h-4" />
          </button>

          <div className="w-6 h-px bg-studio-border my-1.5" />

          {BUBBLE_QUICK_ACTIONS.map((item) => (
            <button
              key={item.kind}
              type="button"
              data-testid={`rail-add-${item.kind}`}
              title={item.label}
              onClick={() => onAddBubble(item.kind)}
              className="w-9 h-9 rounded-lg flex items-center justify-center text-studio-secondary hover:text-studio-text hover:bg-studio-surface transition"
            >
              {item.icon}
            </button>
          ))}

          <div className="w-6 h-px bg-studio-border my-1.5" />

          <button
            type="button"
            data-testid="rail-pages-drawer-btn"
            title="页面与角色/场景设定抽屉"
            onClick={onTogglePagesDrawer}
            className={railBtn(pagesDrawerOpen)}
          >
            <Layers className="w-4 h-4" />
          </button>

          {onOpenReader && (
            <button
              type="button"
              data-testid="rail-reader-btn"
              title="沉浸阅读模式 — 实体双页对开 / 单页 / 手机条漫预览 (快捷键 V)"
              onClick={onOpenReader}
              className={railBtn(false)}
            >
              <BookOpen className="w-4 h-4" />
            </button>
          )}

          {onOpenFilmstripWall && (
            <button
              type="button"
              data-testid="rail-filmstrip-btn"
              title="全书分镜墙与全书四维体检 (快捷键 G)"
              onClick={onOpenFilmstripWall}
              className={railBtn(false)}
            >
              <Film className="w-4 h-4" />
            </button>
          )}

          {onTogglePinboard && (
            <button
              type="button"
              data-testid="rail-pinboard-btn"
              title="浮动人设对照板 — 三视图与配色锁 (快捷键 R)"
              onClick={onTogglePinboard}
              className={railBtn(pinboardOpen)}
            >
              <Pin className="w-4 h-4" />
            </button>
          )}

          <button
            type="button"
            title="一键生成漫画"
            onClick={onOpenWizard}
            className="w-9 h-9 rounded-lg flex items-center justify-center text-indigo-400 hover:text-indigo-300 hover:bg-indigo-500/15 transition"
          >
            <Sparkles className="w-4 h-4" />
          </button>

          <button
            type="button"
            title="实时逐页绘制进度"
            onClick={onOpenProgress}
            className="w-9 h-9 rounded-lg flex items-center justify-center text-studio-secondary hover:text-studio-text hover:bg-studio-surface transition"
          >
            <Activity className="w-4 h-4" />
          </button>
        </>
      )}

      <div className="mt-auto flex flex-col items-center gap-1">
        <button
          type="button"
          title="快捷键与操作指南 (?)"
          onClick={onOpenShortcuts}
          className="w-9 h-9 rounded-lg flex items-center justify-center text-studio-muted hover:text-studio-text hover:bg-studio-surface transition"
        >
          <HelpCircle className="w-4 h-4" />
        </button>
        {studioMode === 'pro' && (
          <button
            type="button"
            title="AI / MCP / CLI 控制中心"
            onClick={onOpenAiBridge}
            className="w-9 h-9 rounded-lg flex items-center justify-center text-studio-muted hover:text-studio-text hover:bg-studio-surface transition"
          >
            <Terminal className="w-4 h-4" />
          </button>
        )}
      </div>
    </aside>
  );
};
