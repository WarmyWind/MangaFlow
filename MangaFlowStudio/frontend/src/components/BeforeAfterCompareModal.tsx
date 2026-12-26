import React, { useEffect, useRef, useState } from 'react';
import {
  Check,
  Columns2,
  Loader2,
  RotateCcw,
  ShieldCheck,
  Sparkles,
  X,
} from 'lucide-react';
import type { VisualQaRepairComparison } from '../types/studio';

interface BeforeAfterCompareModalProps {
  open: boolean;
  comparison: VisualQaRepairComparison | null;
  rollingBack?: boolean;
  onKeep: () => void;
  onRollback?: (panelId: string, version: number) => Promise<void> | void;
  onClose: () => void;
}

export const BeforeAfterCompareModal: React.FC<BeforeAfterCompareModalProps> = ({
  open,
  comparison,
  rollingBack = false,
  onKeep,
  onRollback,
  onClose,
}) => {
  const [splitPct, setSplitPct] = useState<number>(50);
  const draggingRef = useRef(false);
  const stageRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (open) setSplitPct(50);
  }, [open, comparison?.panelId, comparison?.afterImageUrl]);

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
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        e.stopPropagation();
        onClose();
      } else if (e.key === 'ArrowLeft') {
        setSplitPct((p) => Math.max(0, p - 5));
      } else if (e.key === 'ArrowRight') {
        setSplitPct((p) => Math.min(100, p + 5));
      }
    };
    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
    window.addEventListener('keydown', onKey, true);
    return () => {
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onUp);
      window.removeEventListener('keydown', onKey, true);
    };
  }, [open, onClose]);

  if (!open || !comparison) return null;

  const delta =
    typeof comparison.beforeScore === 'number' && typeof comparison.afterScore === 'number'
      ? Math.round(comparison.afterScore - comparison.beforeScore)
      : null;

  return (
    <div
      data-testid="qa-before-after-modal"
      className="fixed inset-0 z-50 spatial-modal-backdrop flex items-center justify-center p-4"
      onClick={onClose}
    >
      <div
        className="w-full max-w-4xl max-h-[90vh] rounded-2xl spatial-modal-sheet bg-studio-panel border border-studio-borderStrong flex flex-col overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="h-14 px-5 border-b border-studio-border flex items-center justify-between gap-3 shrink-0">
          <div className="flex items-center gap-2.5 min-w-0">
            <div className="w-8 h-8 rounded-lg studio-badge-emerald flex items-center justify-center shrink-0">
              <Columns2 className="w-4 h-4" />
            </div>
            <div className="min-w-0">
              <h2 className="text-sm font-semibold text-studio-text truncate">
                {comparison.beforeTitle && comparison.afterTitle
                  ? `双版本滑块对比 · ${comparison.label || comparison.panelId}`
                  : `AI 定向修复前后对比 · ${comparison.label || comparison.panelId}`}
              </h2>
              <p className="text-[11px] text-studio-muted truncate">
                {comparison.summary || '拖动中间滑块对比前后细节，满意则保留，不满意可一键回滚'}
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            {typeof comparison.afterScore === 'number' && (
              <span className="px-2.5 py-1 rounded-full qa-pill-green text-xs font-mono font-semibold flex items-center gap-1">
                <ShieldCheck className="w-3.5 h-3.5" />
                <span>
                  {typeof comparison.beforeScore === 'number'
                    ? `${Math.round(comparison.beforeScore)} → ${Math.round(comparison.afterScore)}`
                    : `${Math.round(comparison.afterScore)} 分`}
                  {delta !== null && delta !== 0 ? ` (${delta > 0 ? `+${delta}` : delta})` : ''}
                </span>
              </span>
            )}
            <button
              type="button"
              onClick={onClose}
              className="w-8 h-8 rounded-lg hover:bg-studio-surface flex items-center justify-center text-studio-muted hover:text-studio-text"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>

        {/* Interactive Before/After Slider Stage */}
        <div className="flex-1 min-h-0 p-4 flex flex-col items-center justify-center bg-studio-app studio-dot-grid overflow-hidden">
          <div
            ref={stageRef}
            data-testid="qa-compare-stage"
            onPointerDown={(e) => {
              draggingRef.current = true;
              const rect = e.currentTarget.getBoundingClientRect();
              if (rect.width > 0) {
                const pct = Math.max(0, Math.min(100, ((e.clientX - rect.left) / rect.width) * 100));
                setSplitPct(Math.round(pct * 10) / 10);
              }
            }}
            className="relative max-w-full max-h-[56vh] aspect-[4/3] w-full rounded-xl overflow-hidden border border-studio-borderStrong bg-[#0d1017] select-none cursor-ew-resize shadow-2xl"
          >
            {/* After Image (Full Base Layer) */}
            <img
              src={comparison.afterImageUrl}
              alt="修复后"
              draggable={false}
              className="absolute inset-0 w-full h-full object-contain pointer-events-none"
            />

            {/* Before Image (Clipped Left Portion with opaque backdrop so differing aspect ratios never bleed through! P1 #3) */}
            <div
              data-testid="qa-compare-before-layer"
              className="absolute inset-0 overflow-hidden bg-[#0d1017] pointer-events-none"
              style={{ clipPath: `inset(0 ${100 - splitPct}% 0 0)` }}
            >
              <img
                src={comparison.beforeImageUrl}
                alt="修复前"
                draggable={false}
                className="w-full h-full object-contain"
              />
            </div>

            {/* Vertical Divider Handle */}
            <div
              className="absolute top-0 bottom-0 w-0.5 bg-white shadow-[0_0_12px_rgba(0,0,0,0.85)] pointer-events-none"
              style={{ left: `${splitPct}%` }}
            >
              <div className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-8 h-8 rounded-full bg-indigo-600 text-white border-2 border-white shadow-lg flex items-center justify-center">
                <Columns2 className="w-4 h-4" />
              </div>
            </div>

            {/* Corner Labels */}
            <span className="absolute top-3 left-3 px-2.5 py-1 rounded-md bg-black/75 text-white text-[11px] font-semibold backdrop-blur-sm border border-white/15 pointer-events-none">
              {comparison.beforeTitle || '修复前 (Before)'}
            </span>
            <span className="absolute top-3 right-3 px-2.5 py-1 rounded-md bg-emerald-600/90 text-white text-[11px] font-semibold backdrop-blur-sm border border-white/15 pointer-events-none">
              {comparison.afterTitle || '修复后 (After)'}
            </span>
          </div>

          {/* Accessible Range Slider Fallback */}
          <div className="w-full max-w-md mt-3 flex items-center gap-3 text-[11px] text-studio-secondary">
            <span className="shrink-0">{comparison.beforeTitle || '修复前'}</span>
            <input
              type="range"
              data-testid="qa-compare-slider"
              min={0}
              max={100}
              value={Math.round(splitPct)}
              onChange={(e) => setSplitPct(Number(e.target.value))}
              className="studio-range flex-1"
            />
            <span className="shrink-0">{comparison.afterTitle || '修复后'}</span>
          </div>

          {comparison.paramDiffs && comparison.paramDiffs.length > 0 && (
            <div
              data-testid="qa-compare-param-diffs"
              className="mt-2.5 flex items-center gap-1.5 flex-wrap justify-center max-w-2xl"
            >
              {comparison.paramDiffs.map((d) => (
                <span
                  key={d.field}
                  className="px-2 py-0.5 rounded-full bg-studio-surface border border-studio-border text-[10.5px] font-mono text-studio-secondary flex items-center gap-1"
                >
                  <span className="font-semibold text-studio-text">{d.label}:</span>
                  <span className="opacity-75 line-through max-w-[96px] truncate">{d.before || '—'}</span>
                  <span>→</span>
                  <span className="studio-accent-text font-semibold max-w-[110px] truncate">{d.after || '—'}</span>
                </span>
              ))}
            </div>
          )}

          {comparison.repairedDefects && comparison.repairedDefects.length > 0 && (
            <div className="mt-2.5 flex items-center gap-1.5 flex-wrap justify-center">
              {comparison.repairedDefects.map((item, idx) => (
                <span
                  key={idx}
                  className="px-2 py-0.5 rounded-full studio-badge-indigo text-[10.5px] font-medium flex items-center gap-1"
                >
                  <Sparkles className="w-3 h-3" />
                  <span>{item}</span>
                </span>
              ))}
            </div>
          )}
        </div>

        {/* Footer Actions */}
        <div className="px-5 py-3 border-t border-studio-border bg-studio-panel flex items-center justify-between gap-3 flex-wrap shrink-0">
          <div className="text-[11px] text-studio-muted">
            {comparison.rollbackVersion
              ? `系统已自动保留修复前快照 (v${comparison.rollbackVersion})，随时可无损回滚`
              : '提示：也可在右侧面板历史版本条中切换任意旧版本'}
          </div>
          <div className="flex items-center gap-2">
            {comparison.rollbackVersion && onRollback && (
              <button
                type="button"
                data-testid="qa-compare-rollback-btn"
                disabled={rollingBack}
                onClick={() => void onRollback(comparison.panelId, comparison.rollbackVersion!)}
                className="h-9 px-3.5 rounded-lg studio-danger-btn text-xs font-semibold flex items-center gap-1.5 disabled:opacity-50"
              >
                {rollingBack ? (
                  <Loader2 className="w-3.5 h-3.5 animate-spin" />
                ) : (
                  <RotateCcw className="w-3.5 h-3.5" />
                )}
                <span>一键回滚至修复前 (v{comparison.rollbackVersion})</span>
              </button>
            )}
            <button
              type="button"
              data-testid="qa-compare-keep-btn"
              onClick={onKeep}
              className="h-9 px-4 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-semibold flex items-center gap-1.5 shadow-sm"
            >
              <Check className="w-3.5 h-3.5" />
              <span>保留修复结果</span>
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
