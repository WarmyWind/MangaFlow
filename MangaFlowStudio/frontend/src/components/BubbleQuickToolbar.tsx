import React, { useEffect, useRef, useState } from 'react';
import {
  ArrowDown,
  ArrowDownLeft,
  ArrowDownRight,
  ArrowLeft,
  ArrowRight,
  ArrowUp,
  ArrowUpLeft,
  ArrowUpRight,
  Circle,
  Cloud,
  Compass,
  Loader2,
  MessageCircle,
  Minus,
  Plus,
  Sparkles,
  Square,
  Zap,
} from 'lucide-react';
import { FALLBACK_SFX_STYLES } from './VisualJuiceStudioCard';
import type { BubbleKind, BubbleTailDir, SceneBubble, SfxStylePreset } from '../types/studio';

interface BubbleQuickToolbarProps {
  bubble: SceneBubble | null;
  smartLayoutBusy: boolean;
  sfxStyles?: SfxStylePreset[];
  onUpdateBubble: (bubbleId: string, patch: Partial<SceneBubble>) => void;
  onSmartLayoutPage: () => void;
}

const STYLE_PILLS: { kind: BubbleKind; label: string; icon: React.ReactNode }[] = [
  { kind: 'speech', label: '对话', icon: <MessageCircle className="w-3 h-3" /> },
  { kind: 'shout', label: '怒吼', icon: <Zap className="w-3 h-3" /> },
  { kind: 'thought', label: '心声', icon: <Cloud className="w-3 h-3" /> },
  { kind: 'narration', label: '旁白', icon: <Square className="w-3 h-3" /> },
];

const COMPASS_CELLS: {
  dir: BubbleTailDir;
  label: string;
  icon: React.ReactNode;
}[] = [
  { dir: 'tl', label: '左上', icon: <ArrowUpLeft className="w-3.5 h-3.5" /> },
  { dir: 't', label: '正上', icon: <ArrowUp className="w-3.5 h-3.5" /> },
  { dir: 'tr', label: '右上', icon: <ArrowUpRight className="w-3.5 h-3.5" /> },
  { dir: 'l', label: '正左', icon: <ArrowLeft className="w-3.5 h-3.5" /> },
  { dir: 'none', label: '无尾', icon: <Circle className="w-2.5 h-2.5" /> },
  { dir: 'r', label: '正右', icon: <ArrowRight className="w-3.5 h-3.5" /> },
  { dir: 'bl', label: '左下', icon: <ArrowDownLeft className="w-3.5 h-3.5" /> },
  { dir: 'b', label: '正下', icon: <ArrowDown className="w-3.5 h-3.5" /> },
  { dir: 'br', label: '右下', icon: <ArrowDownRight className="w-3.5 h-3.5" /> },
];

export const BubbleQuickToolbar: React.FC<BubbleQuickToolbarProps> = ({
  bubble,
  smartLayoutBusy,
  sfxStyles = FALLBACK_SFX_STYLES,
  onUpdateBubble,
  onSmartLayoutPage,
}) => {
  const [compassOpen, setCompassOpen] = useState(false);
  const compassRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    setCompassOpen(false);
  }, [bubble?.id]);

  useEffect(() => {
    if (!compassOpen) return;
    const onDocDown = (e: MouseEvent) => {
      if (compassRef.current && !compassRef.current.contains(e.target as Node)) {
        setCompassOpen(false);
      }
    };
    const onKeyCapture = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        e.stopPropagation();
        setCompassOpen(false);
      }
    };
    document.addEventListener('mousedown', onDocDown);
    window.addEventListener('keydown', onKeyCapture, true);
    return () => {
      document.removeEventListener('mousedown', onDocDown);
      window.removeEventListener('keydown', onKeyCapture, true);
    };
  }, [compassOpen]);

  if (!bubble) return null;

  const activeDir: BubbleTailDir = (bubble.tail_dir || 'none') as BubbleTailDir;
  const activeCell = COMPASS_CELLS.find((c) => c.dir === activeDir) || COMPASS_CELLS[4];
  const isSfxOrTitle = bubble.kind === 'sfx' || bubble.kind === 'title';

  return (
    <div
      data-testid="bubble-quick-toolbar"
      className="absolute top-2.5 left-1/2 -translate-x-1/2 z-30 flex items-center flex-nowrap whitespace-nowrap gap-1 px-1.5 py-1 rounded-xl bg-studio-panel/95 backdrop-blur border border-studio-borderStrong ring-1 ring-black/15 dark:ring-white/10 shadow-[0_8px_28px_rgba(0,0,0,0.34)] max-w-[calc(100%-16px)]"
    >
      {/* Contextual: 6 SFX Art Style Swatches when SFX/Title selected, else 4 Speech Style Pills */}
      {isSfxOrTitle ? (
        <div
          data-testid="bubble-quick-sfx-bar"
          className="flex items-center gap-0.5 bg-studio-surface p-0.5 rounded-lg border border-studio-border shrink-0"
        >
          {(sfxStyles.length > 0 ? sfxStyles : FALLBACK_SFX_STYLES).map((st) => {
            const active = bubble.sfx_style === st.id;
            return (
              <button
                key={st.id}
                type="button"
                data-testid={`bubble-quick-sfx-${st.id}`}
                onClick={() =>
                  onUpdateBubble(bubble.id, {
                    sfx_style: st.id,
                    fill: st.fill,
                    sfx_outline_color: st.outline,
                    sfx_shadow: true,
                    sfx_scale_y: st.scale_y,
                  })
                }
                title={`切换艺术字风格：${st.label}`}
                className={`h-6 px-1.5 rounded-md text-[10.5px] font-bold flex items-center gap-1 transition ${
                  active
                    ? 'bg-indigo-600 text-white shadow-sm'
                    : 'text-studio-secondary hover:text-studio-text'
                }`}
              >
                <span
                  className="w-2.5 h-2.5 rounded-full border border-black/30 shrink-0"
                  style={{ backgroundColor: st.fill }}
                />
                <span className="hidden xl:inline">{st.label.slice(0, 2)}</span>
              </button>
            );
          })}
        </div>
      ) : (
        <div className="flex items-center gap-0.5 bg-studio-surface p-0.5 rounded-lg border border-studio-border shrink-0">
          {STYLE_PILLS.map((p) => {
            const active = bubble.kind === p.kind;
            return (
              <button
                key={p.kind}
                type="button"
                data-testid={`bubble-quick-style-${p.kind}`}
                onClick={() => onUpdateBubble(bubble.id, { kind: p.kind })}
                className={`h-6 px-1.5 2xl:px-2 rounded-md text-[11px] font-medium flex items-center gap-1 transition ${
                  active
                    ? 'bg-indigo-600 text-white shadow-sm'
                    : 'text-studio-secondary hover:text-studio-text'
                }`}
              >
                {p.icon}
                <span>{p.label}</span>
              </button>
            );
          })}
        </div>
      )}

      <div className="w-px h-4 bg-studio-border shrink-0" />

      {/* 8-Way Tail Direction Visual Mini-Compass */}
      <div className="relative shrink-0" ref={compassRef}>
        <button
          type="button"
          data-testid="bubble-compass-toggle"
          onClick={() => setCompassOpen((v) => !v)}
          title="8 方向气泡尖尾罗盘（↖ ↑ ↗ ← • → ↙ ↓ ↘）"
          className={`h-7 px-1.5 2xl:px-2 rounded-md border text-[11px] font-medium flex items-center gap-1 transition ${
            compassOpen
              ? 'studio-badge-indigo'
              : 'bg-studio-surface hover:bg-studio-hover border-studio-border text-studio-text'
          }`}
        >
          <Compass className="w-3.5 h-3.5 studio-accent-text" />
          <span className="hidden 2xl:inline">尖尾</span>
          <span className="inline-flex items-center justify-center w-4 h-4 rounded bg-studio-panel border border-studio-border">
            {activeCell.icon}
          </span>
        </button>

        {compassOpen && (
          <div
            data-testid="bubble-compass-grid"
            className="absolute left-1/2 -translate-x-1/2 mt-1.5 p-2 rounded-xl bg-studio-panel border border-studio-borderStrong shadow-float z-50 w-[132px]"
          >
            <div className="text-[10px] font-semibold text-studio-muted text-center mb-1.5">
              8 向气泡尖尾罗盘
            </div>
            <div className="grid grid-cols-3 gap-1">
              {COMPASS_CELLS.map((cell) => {
                const isSel =
                  activeDir === cell.dir || (cell.dir === 'none' && (!bubble.tail_dir || bubble.tail_dir === 'none'));
                return (
                  <button
                    key={cell.dir}
                    type="button"
                    data-testid={`bubble-compass-dir-${cell.dir}`}
                    title={`尖尾方向：${cell.label}`}
                    onClick={() => {
                      onUpdateBubble(bubble.id, {
                        tail_dir: cell.dir === 'none' ? '' : cell.dir,
                        tail_style: cell.dir === 'none' ? 'none' : 'auto',
                      });
                      setCompassOpen(false);
                    }}
                    className={`h-8 rounded-lg border flex items-center justify-center transition ${
                      isSel
                        ? 'bg-indigo-600 border-indigo-500 text-white shadow-sm'
                        : 'bg-studio-surface hover:bg-studio-hover border-studio-border text-studio-secondary hover:text-studio-text'
                    }`}
                  >
                    {cell.icon}
                  </button>
                );
              })}
            </div>
          </div>
        )}
      </div>

      <div className="w-px h-4 bg-studio-border mx-0.5 shrink-0" />

      {/* Font Size - / + Stepper */}
      <div className="flex items-center gap-0.5 bg-studio-surface p-0.5 rounded-lg border border-studio-border shrink-0">
        <button
          type="button"
          data-testid="bubble-quick-font-dec"
          title="缩小字号 (-2px)"
          onClick={() =>
            onUpdateBubble(bubble.id, { font_size: Math.max(14, (bubble.font_size || 28) - 2) })
          }
          className="w-6 h-6 rounded flex items-center justify-center text-studio-secondary hover:text-studio-text hover:bg-studio-hover transition"
        >
          <Minus className="w-3 h-3" />
        </button>
        <span
          data-testid="bubble-quick-font-size"
          className="px-1 text-[11px] font-mono font-semibold text-studio-text min-w-[34px] text-center"
        >
          {bubble.font_size || 28}
        </span>
        <button
          type="button"
          data-testid="bubble-quick-font-inc"
          title="放大字号 (+2px)"
          onClick={() =>
            onUpdateBubble(bubble.id, { font_size: Math.min(120, (bubble.font_size || 28) + 2) })
          }
          className="w-6 h-6 rounded flex items-center justify-center text-studio-secondary hover:text-studio-text hover:bg-studio-hover transition"
        >
          <Plus className="w-3 h-3" />
        </button>
      </div>

      {/* Vertical / Horizontal Toggle */}
      <button
        type="button"
        data-testid="bubble-quick-orient-btn"
        onClick={() =>
          onUpdateBubble(bubble.id, {
            orientation: bubble.orientation === 'vertical' ? 'horizontal' : 'vertical',
          })
        }
        title="一键切换竖排 / 横排文字"
        className="h-7 px-2 rounded-md bg-studio-surface hover:bg-studio-hover border border-studio-border text-[11px] font-medium text-studio-text shrink-0 transition"
      >
        {bubble.orientation === 'vertical' ? '竖排' : '横排'}
      </button>

      <div className="w-px h-4 bg-studio-border mx-0.5 shrink-0" />

      {/* 1-Click Anti-Face Smart Bubble Auto-Layout */}
      <button
        type="button"
        data-testid="bubble-smart-layout-btn"
        disabled={smartLayoutBusy}
        onClick={onSmartLayoutPage}
        title="AI 自动避开人物面部与画格边缘，智能重排本页气泡"
        className="h-7 px-2 rounded-md bg-emerald-600 hover:bg-emerald-500 text-white text-[11px] font-semibold flex items-center gap-1 shadow-sm shrink-0 disabled:opacity-50 transition"
      >
        {smartLayoutBusy ? (
          <Loader2 className="w-3 h-3 animate-spin" />
        ) : (
          <Sparkles className="w-3 h-3" />
        )}
        <span className="hidden 2xl:inline">一键避让人脸</span>
        <span className="2xl:hidden">避让人脸</span>
      </button>
    </div>
  );
};
