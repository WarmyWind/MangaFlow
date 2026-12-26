import React, { useEffect, useRef, useState } from 'react';
import {
  BookOpen,
  Bot,
  Focus,
  History,
  LayoutGrid,
  Maximize2,
  Redo2,
  Save,
  Undo2,
  User,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';

export interface HistoryTimelineEntry {
  index: number;
  label: string;
  origin: 'human' | 'ai';
}

interface CanvasFloatingBarProps {
  zoom: number;
  canUndo: boolean;
  canRedo: boolean;
  undoLabel: string;
  redoLabel: string;
  historyEntries?: HistoryTimelineEntry[];
  historyIdx?: number;
  selectionLabel: string;
  saving: boolean;
  layoutDirectorOpen?: boolean;
  swapModeActive?: boolean;
  hasSourcePage?: boolean;
  sourceCompareOpen?: boolean;
  zenMode?: boolean;
  onZoomIn: () => void;
  onZoomOut: () => void;
  onZoomFit: () => void;
  onZoom100: () => void;
  onUndo: () => void;
  onRedo: () => void;
  onJumpHistory?: (index: number) => void;
  onToggleLayoutDirector?: () => void;
  onToggleSourceCompare?: () => void;
  onToggleZenMode?: () => void;
  onSavePagePng: () => void;
}

export const CanvasFloatingBar: React.FC<CanvasFloatingBarProps> = ({
  zoom,
  canUndo,
  canRedo,
  undoLabel,
  redoLabel,
  historyEntries = [],
  historyIdx = 0,
  selectionLabel,
  saving,
  layoutDirectorOpen = false,
  swapModeActive = false,
  hasSourcePage = false,
  sourceCompareOpen = false,
  zenMode = false,
  onZoomIn,
  onZoomOut,
  onZoomFit,
  onZoom100,
  onUndo,
  onRedo,
  onJumpHistory,
  onToggleLayoutDirector,
  onToggleSourceCompare,
  onToggleZenMode,
  onSavePagePng,
}) => {
  const [historyOpen, setHistoryOpen] = useState(false);
  const historyRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!historyOpen) return;
    const onDocDown = (e: MouseEvent) => {
      if (historyRef.current && !historyRef.current.contains(e.target as Node)) {
        setHistoryOpen(false);
      }
    };
    const onKeyCapture = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        e.stopPropagation();
        setHistoryOpen(false);
      }
    };
    document.addEventListener('mousedown', onDocDown);
    window.addEventListener('keydown', onKeyCapture, true);
    return () => {
      document.removeEventListener('mousedown', onDocDown);
      window.removeEventListener('keydown', onKeyCapture, true);
    };
  }, [historyOpen]);

  return (
    <div
      data-testid="canvas-floating-bar"
      className="absolute bottom-4 left-1/2 -translate-x-1/2 z-20 h-10 flex items-center flex-nowrap whitespace-nowrap gap-0.5 px-2 rounded-full spatial-dock border border-studio-borderStrong max-w-[calc(100%-24px)]"
    >
      <button
        type="button"
        data-testid="undo-btn"
        disabled={!canUndo}
        onClick={onUndo}
        title={canUndo ? `撤销：${undoLabel} (Ctrl+Z)` : '无可撤销操作 (Ctrl+Z)'}
        className="w-7 h-7 shrink-0 rounded-full flex items-center justify-center text-studio-secondary hover:text-studio-text hover:bg-studio-surface/80 disabled:opacity-30 active:scale-[0.94] transition"
      >
        <Undo2 className="w-3.5 h-3.5" />
      </button>
      <button
        type="button"
        data-testid="redo-btn"
        disabled={!canRedo}
        onClick={onRedo}
        title={canRedo ? `重做：${redoLabel} (Ctrl+Y)` : '无可重做操作 (Ctrl+Y)'}
        className="w-7 h-7 shrink-0 rounded-full flex items-center justify-center text-studio-secondary hover:text-studio-text hover:bg-studio-surface/80 disabled:opacity-30 active:scale-[0.94] transition"
      >
        <Redo2 className="w-3.5 h-3.5" />
      </button>

      {/* Named Undo / Redo History Timeline Popover */}
      {onJumpHistory && (
        <div className="relative shrink-0" ref={historyRef}>
          <button
            type="button"
            data-testid="canvas-history-btn"
            onClick={() => setHistoryOpen((v) => !v)}
            title="操作历史时间线（点击任意节点一键穿越回退）"
            className={`h-7 px-2 rounded-full flex items-center gap-1 text-[11px] font-medium active:scale-[0.96] transition ${
              historyOpen
                ? 'bg-indigo-600 text-white shadow-sm'
                : 'text-studio-secondary hover:text-studio-text hover:bg-studio-surface/80'
            }`}
          >
            <History className="w-3.5 h-3.5 shrink-0" />
            <span className="hidden 2xl:inline">历史</span>
            {historyEntries.length > 1 && (
              <span className="text-[10px] font-mono opacity-75">
                {historyIdx + 1}/{historyEntries.length}
              </span>
            )}
          </button>

          {historyOpen && (
            <div
              data-testid="canvas-history-popover"
              className="absolute bottom-full left-0 mb-2 w-[276px] max-h-[300px] rounded-xl spatial-popover border border-studio-borderStrong flex flex-col overflow-hidden z-50"
            >
              <div className="px-3 py-2 border-b border-studio-border flex items-center justify-between text-[11px]">
                <span className="font-semibold text-studio-text flex items-center gap-1.5">
                  <History className="w-3.5 h-3.5 studio-accent-text" />
                  <span>操作历史时间线</span>
                </span>
                <span className="font-mono text-studio-muted">
                  共 {historyEntries.length} 步
                </span>
              </div>
              <div className="flex-1 min-h-0 overflow-y-auto studio-scroll p-1.5 space-y-1">
                {historyEntries.length === 0 ? (
                  <div className="py-4 text-center text-[11px] text-studio-muted">暂无历史记录</div>
                ) : (
                  [...historyEntries].reverse().map((item) => {
                    const isCurrent = item.index === historyIdx;
                    const isFuture = item.index > historyIdx;
                    return (
                      <button
                        key={item.index}
                        type="button"
                        data-testid={`history-entry-${item.index}`}
                        onClick={() => {
                          onJumpHistory(item.index);
                          setHistoryOpen(false);
                        }}
                        className={`w-full px-2.5 py-1.5 rounded-lg text-left text-[11px] flex items-center justify-between gap-2 transition ${
                          isCurrent
                            ? 'bg-indigo-600 text-white font-semibold shadow-sm'
                            : isFuture
                              ? 'text-studio-muted opacity-65 hover:opacity-100 hover:bg-studio-surface'
                              : 'text-studio-text hover:bg-studio-surface'
                        }`}
                      >
                        <span className="flex items-center gap-1.5 min-w-0 truncate">
                          {item.origin === 'ai' ? (
                            <Bot className="w-3 h-3 shrink-0 opacity-85" />
                          ) : (
                            <User className="w-3 h-3 shrink-0 opacity-80" />
                          )}
                          <span className="truncate">{item.label}</span>
                        </span>
                        <span className="text-[9.5px] font-mono shrink-0 opacity-80">
                          {isCurrent ? '当前' : `#${item.index + 1}`}
                        </span>
                      </button>
                    );
                  })
                )}
              </div>
            </div>
          )}
        </div>
      )}

      <div className="w-px h-4 bg-studio-border mx-0.5 shrink-0" />

      {/* On-Canvas Layout Director Popover Trigger */}
      {onToggleLayoutDirector && (
        <>
          <button
            type="button"
            data-testid="canvas-layout-director-btn"
            onClick={onToggleLayoutDirector}
            title="版面导演：切换画格模板、互换画格 (A↔B)、页氛围与格距框线"
            className={`h-7 px-2.5 shrink-0 rounded-full text-[11px] font-medium flex items-center gap-1 whitespace-nowrap active:scale-[0.96] transition ${
              layoutDirectorOpen || swapModeActive
                ? 'bg-indigo-600 text-white shadow-sm'
                : 'text-studio-text hover:bg-studio-surface/85'
            }`}
          >
            <LayoutGrid className="w-3.5 h-3.5 shrink-0 studio-accent-text" />
            <span>{swapModeActive ? '点选目标格' : '版面导演'}</span>
          </button>
          <div className="w-px h-4 bg-studio-border mx-0.5 shrink-0" />
        </>
      )}

      {/* Milestone 6: 1-Click Original Manga Source Compare Toggle (when project has source_pages!) */}
      {hasSourcePage && onToggleSourceCompare && (
        <>
          <button
            type="button"
            data-testid="canvas-source-compare-btn"
            onClick={onToggleSourceCompare}
            title="原漫对照模式：滑块 / 并排对比原作漫画与商业重绘页面"
            className={`h-7 px-2.5 shrink-0 rounded-full text-[11px] font-semibold flex items-center gap-1 whitespace-nowrap active:scale-[0.96] transition ${
              sourceCompareOpen
                ? 'bg-amber-700 text-white shadow-sm'
                : 'studio-amber-text hover:bg-amber-500/15'
            }`}
          >
            <BookOpen className="w-3.5 h-3.5 shrink-0" />
            <span>对照原漫</span>
          </button>
          <div className="w-px h-4 bg-studio-border mx-0.5 shrink-0" />
        </>
      )}

      <button
        type="button"
        onClick={onZoomOut}
        title="缩小"
        className="w-7 h-7 shrink-0 rounded-full flex items-center justify-center text-studio-secondary hover:text-studio-text hover:bg-studio-surface/80 active:scale-[0.94] transition"
      >
        <ZoomOut className="w-3.5 h-3.5" />
      </button>
      <button
        type="button"
        onClick={onZoom100}
        title="重置 100%"
        className="h-7 px-1.5 shrink-0 rounded-full text-[11.5px] font-mono tabular-nums font-semibold text-studio-text hover:bg-studio-surface/80 transition min-w-[44px] whitespace-nowrap active:scale-[0.96]"
      >
        {Math.round(zoom * 100)}%
      </button>
      <button
        type="button"
        onClick={onZoomIn}
        title="放大"
        className="w-7 h-7 shrink-0 rounded-full flex items-center justify-center text-studio-secondary hover:text-studio-text hover:bg-studio-surface/80 active:scale-[0.94] transition"
      >
        <ZoomIn className="w-3.5 h-3.5" />
      </button>
      <button
        type="button"
        onClick={onZoomFit}
        title="适应画布窗口"
        className="h-7 px-2 shrink-0 rounded-full text-[11px] font-medium text-studio-secondary hover:text-studio-text hover:bg-studio-surface/80 flex items-center gap-1 whitespace-nowrap active:scale-[0.96] transition"
      >
        <Maximize2 className="w-3 h-3 shrink-0" />
        <span className="hidden xl:inline">适应</span>
      </button>

      <div className="w-px h-4 bg-studio-border mx-0.5 shrink-0" />

      <button
        type="button"
        disabled={saving}
        onClick={onSavePagePng}
        title="将当前排版画布保存为页面 PNG"
        className="h-7 px-2.5 shrink-0 rounded-full text-[11.5px] font-semibold text-studio-text hover:bg-studio-surface/85 flex items-center gap-1 whitespace-nowrap disabled:opacity-50 active:scale-[0.96] transition"
      >
        <Save className="w-3.5 h-3.5 studio-accent-text shrink-0" />
        <span className="hidden xl:inline">{saving ? '保存中…' : '保存页面'}</span>
        <span className="xl:hidden">{saving ? '…' : '保存'}</span>
      </button>

      {onToggleZenMode && (
        <>
          <div className="w-px h-4 bg-studio-border mx-0.5 shrink-0" />
          <button
            type="button"
            data-testid="canvas-zen-mode-btn"
            onClick={onToggleZenMode}
            title={zenMode ? '退出禅意专注模式 (Tab)' : '禅意专注模式：收起四周面板沉浸精修 (Tab)'}
            className={`w-7 h-7 shrink-0 rounded-full flex items-center justify-center active:scale-[0.94] transition ${
              zenMode
                ? 'bg-indigo-600 text-white shadow-sm'
                : 'text-studio-secondary hover:text-studio-text hover:bg-studio-surface/80'
            }`}
          >
            <Focus className="w-3.5 h-3.5" />
          </button>
        </>
      )}

      {selectionLabel && (
        <>
          <div className="w-px h-4 bg-studio-border mx-0.5 shrink-0 hidden 2xl:block" />
          <span className="hidden 2xl:inline-block px-1.5 text-[11px] font-mono studio-accent-text max-w-[124px] truncate whitespace-nowrap">
            {selectionLabel}
          </span>
        </>
      )}
    </div>
  );
};
