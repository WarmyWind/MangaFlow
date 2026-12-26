import { pageMapping } from '../utils/formatters';
import type { PageScene } from '../types/studio';
import React, { useEffect, useRef, useState } from 'react';
import { BookOpen, LayoutPanelLeft, SlidersHorizontal, X } from 'lucide-react';
import { AmbientBackdrop } from './AmbientBackdrop';
import { LiquidTabs } from './LiquidTabs';
import { SpatialSplitDivider } from './spatial2100';

interface SourceCompareOverlayProps {
  open: boolean;
  pageNum: number;
  origin?: Pick<PageScene, 'source_page_number' | 'source_page_numbers'>;
  sourceImageUrl: string;
  redrawnImageUrl: string;
  onClose: () => void;
}

export const SourceCompareOverlay: React.FC<SourceCompareOverlayProps> = ({
  open,
  pageNum,
  origin,
  sourceImageUrl,
  redrawnImageUrl,
  onClose,
}) => {
  const mapping = pageMapping(pageNum, origin);
  const [compareMode, setCompareMode] = useState<'split' | 'side'>('split');
  const [splitPct, setSplitPct] = useState<number>(50);
  const draggingRef = useRef(false);
  const stageRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (open) setSplitPct(50);
  }, [open, pageNum, sourceImageUrl]);

  useEffect(() => {
    if (!open) return;
    const onMove = (e: PointerEvent) => {
      if (!draggingRef.current || !stageRef.current) return;
      const rect = stageRef.current.getBoundingClientRect();
      if (rect.width <= 0) return;
      const pct = Math.max(0, Math.min(100, ((e.clientX - rect.left) / rect.width) * 100));
      setSplitPct(Math.round(pct * 10) / 10);
    };
    const onUp = () => {
      draggingRef.current = false;
    };
    const onKeyCapture = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        e.stopPropagation();
        onClose();
      } else if (compareMode === 'split' && e.key === 'ArrowLeft') {
        e.preventDefault();
        setSplitPct((p) => Math.max(0, p - 5));
      } else if (compareMode === 'split' && e.key === 'ArrowRight') {
        e.preventDefault();
        setSplitPct((p) => Math.min(100, p + 5));
      }
    };
    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
    window.addEventListener('keydown', onKeyCapture, true);
    return () => {
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onUp);
      window.removeEventListener('keydown', onKeyCapture, true);
    };
  }, [compareMode, onClose, open]);

  if (!open) return null;

  return (
    <div
      data-testid="source-compare-overlay"
      className="absolute inset-0 z-30 bg-studio-app/82 backdrop-blur-xl flex flex-col overflow-hidden"
    >
      {/* Adaptive Ambient Halo softly illuminating the Source Compare stage */}
      <AmbientBackdrop imageUrl={redrawnImageUrl || sourceImageUrl} variant="canvas" />

      {/* Compact Top Control Ribbon */}
      <div className="relative z-10 h-11 px-4 border-b border-studio-border spatial-glass flex items-center justify-between gap-2 shrink-0">
        <div className="flex items-center gap-2 min-w-0">
          <BookOpen className="w-4 h-4 studio-amber-text shrink-0" />
          <span className="text-[13px] font-semibold text-studio-text truncate" title={mapping?.label}>
            {mapping?.label ?? `原漫对照模式 · 第 ${pageNum} 页（原作漫画 ↔ 商业重绘）`}
          </span>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <LiquidTabs<'split' | 'side'>
            value={compareMode}
            onChange={setCompareMode}
            buttonClassName="h-6 px-2 text-[11px] font-semibold"
            options={[
              {
                id: 'split',
                testId: 'source-compare-mode-split',
                icon: <SlidersHorizontal className="w-3 h-3" />,
                label: '滑块对比',
              },
              {
                id: 'side',
                testId: 'source-compare-mode-side',
                icon: <LayoutPanelLeft className="w-3 h-3" />,
                label: '并排对照',
              },
            ]}
          />

          <button
            type="button"
            data-testid="source-compare-close-btn"
            onClick={onClose}
            title="退出原漫对照 (Esc)"
            className="h-7 px-2.5 rounded-lg bg-studio-surface/80 hover:bg-studio-hover border border-studio-border text-xs font-medium text-studio-text flex items-center gap-1 transition active:scale-[0.97]"
          >
            <X className="w-3.5 h-3.5" />
            <span>返回画布</span>
          </button>
        </div>
      </div>

      {/* Main Comparison Stage */}
      <div className="relative z-10 flex-1 min-h-0 p-4 pb-16 flex flex-col items-center justify-center overflow-hidden">
        {compareMode === 'split' ? (
          <>
            <div
              ref={stageRef}
              data-testid="source-compare-split-stage"
              onPointerDown={(e) => {
                draggingRef.current = true;
                const rect = e.currentTarget.getBoundingClientRect();
                if (rect.width > 0) {
                  const pct = Math.max(0, Math.min(100, ((e.clientX - rect.left) / rect.width) * 100));
                  setSplitPct(Math.round(pct * 10) / 10);
                }
              }}
              className="relative h-full max-h-[calc(100vh-225px)] aspect-[210/297] max-w-full rounded-xl overflow-hidden border border-studio-borderStrong bg-[#0d1017] shadow-2xl select-none cursor-ew-resize"
            >
              {/* Right / Base Layer: Redrawn Manga Page */}
              {redrawnImageUrl ? (
                <img
                  src={redrawnImageUrl}
                  alt={`重绘第 ${pageNum} 页`}
                  draggable={false}
                  className="absolute inset-0 w-full h-full object-contain bg-white pointer-events-none"
                />
              ) : (
                <div className="absolute inset-0 flex items-center justify-center text-xs text-slate-400">
                  重绘画布尚未合页
                </div>
              )}

              {/* Left / Clipped Layer: Original Manga Source Page */}
              <div
                data-testid="source-compare-left-layer"
                className="absolute inset-0 overflow-hidden bg-white pointer-events-none"
                style={{ clipPath: `inset(0 ${100 - splitPct}% 0 0)` }}
              >
                <img
                  src={sourceImageUrl}
                  alt={`原作第 ${pageNum} 页`}
                  draggable={false}
                  className="w-full h-full object-contain bg-white"
                />
              </div>

              {/* Luminous Photonic Split Divider + Frosted Orb Handle + ARIA Slider */}
              <SpatialSplitDivider
                value={splitPct}
                onChange={setSplitPct}
                stageRef={stageRef}
                dragging={draggingRef.current}
              />

              <span className="absolute top-2.5 left-2.5 px-2 py-0.5 rounded-md bg-amber-700/95 text-white text-[10.5px] font-semibold shadow-sm pointer-events-none backdrop-blur-sm">
                {mapping?.source ?? `原作漫画 · P${pageNum}`}
              </span>
              <span className="absolute top-2.5 right-2.5 px-2 py-0.5 rounded-md bg-indigo-600/95 text-white text-[10.5px] font-semibold shadow-sm pointer-events-none backdrop-blur-sm">
                {mapping ? '工程' : '商业重绘 · '} P{pageNum}
              </span>
            </div>

            <div className="w-full max-w-sm mt-3 flex items-center gap-2.5 text-[11px] text-studio-secondary">
              <span className="shrink-0 font-medium">原作</span>
              <input
                type="range"
                data-testid="source-compare-slider"
                min={0}
                max={100}
                value={Math.round(splitPct)}
                style={{ '--range-pct': `${splitPct}%` } as React.CSSProperties}
                onChange={(e) => setSplitPct(Number(e.target.value))}
                className="spatial-cinema-range flex-1"
              />
              <span className="shrink-0 font-medium">重绘</span>
            </div>
          </>
        ) : (
          <div
            data-testid="source-compare-side-stage"
            className="w-full h-full max-h-[calc(100vh-200px)] grid grid-cols-2 gap-4 items-center justify-items-center"
          >
            <div className="relative h-full aspect-[210/297] max-w-full rounded-xl overflow-hidden border border-studio-borderStrong bg-white shadow-xl">
              <img
                src={sourceImageUrl}
                alt={`原作第 ${pageNum} 页`}
                className="w-full h-full object-contain bg-white"
              />
              <span className="absolute top-2.5 left-2.5 px-2 py-0.5 rounded-md bg-amber-600/90 text-white text-[10.5px] font-semibold">
                {mapping?.source ?? `原作漫画 · P${pageNum}`}
              </span>
            </div>
            <div className="relative h-full aspect-[210/297] max-w-full rounded-xl overflow-hidden border border-studio-borderStrong bg-white shadow-xl">
              <img
                src={redrawnImageUrl}
                alt={`重绘第 ${pageNum} 页`}
                className="w-full h-full object-contain bg-white"
              />
              <span className="absolute top-2.5 right-2.5 px-2 py-0.5 rounded-md bg-indigo-600/90 text-white text-[10.5px] font-semibold">
                {mapping ? '工程' : '商业重绘 · '} P{pageNum}
              </span>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
