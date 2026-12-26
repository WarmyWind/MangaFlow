import React, { useState } from 'react';
import {
  AlertTriangle,
  ChevronDown,
  ChevronUp,
  Loader2,
  ShieldCheck,
  Sparkles,
} from 'lucide-react';
import type { DriftWarningItem } from '../utils/driftLinter';

interface DriftLintBadgeProps {
  warnings: DriftWarningItem[];
  characterId?: string;
  compact?: boolean;
  showCleanBadge?: boolean;
  busy?: boolean;
  onAutoOptimize?: () => Promise<void> | void;
}

export const DriftLintBadge: React.FC<DriftLintBadgeProps> = ({
  warnings,
  characterId,
  compact = false,
  showCleanBadge = true,
  busy = false,
  onAutoOptimize,
}) => {
  const [expanded, setExpanded] = useState(false);

  if (!warnings || warnings.length === 0) {
    if (!showCleanBadge) return null;
    return (
      <div
        data-testid={characterId ? `drift-clean-badge-${characterId}` : 'drift-clean-badge'}
        className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full qa-pill-green text-[10.5px] font-medium"
        title="未检测到易漂移的微米级细节设定，出图一致性更稳定"
      >
        <ShieldCheck className="w-3 h-3 shrink-0" />
        <span>抗漂移体检通过</span>
      </div>
    );
  }

  if (compact) {
    return (
      <span
        data-testid={characterId ? `drift-warn-chip-${characterId}` : 'drift-warn-chip'}
        title={warnings.map((w) => `${w.title}：${w.reason}`).join('\n')}
        className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-full studio-badge-amber text-[10px] font-medium shrink-0"
      >
        <AlertTriangle className="w-3 h-3 shrink-0" />
        <span>{warnings.length} 项易漂移风险</span>
      </span>
    );
  }

  const hasMediumOrHigh = warnings.some((w) => w.severity === 'high' || w.severity === 'medium');

  return (
    <div
      data-testid={characterId ? `drift-lint-banner-${characterId}` : 'drift-lint-banner'}
      className={`rounded-xl border p-2.5 space-y-2 transition ${
        hasMediumOrHigh ? 'studio-badge-amber' : 'studio-badge-neutral'
      }`}
    >
      <div className="flex items-center justify-between gap-2 flex-wrap">
        <button
          type="button"
          onClick={() => setExpanded((v) => !v)}
          className="flex items-center gap-1.5 text-left min-w-0 flex-1"
        >
          <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
          <span className="text-[11.5px] font-semibold truncate">
            抗漂移体检提醒：发现 {warnings.length} 处易导致 AI 画崩的微小细节
          </span>
          {expanded ? (
            <ChevronUp className="w-3.5 h-3.5 shrink-0 opacity-75" />
          ) : (
            <ChevronDown className="w-3.5 h-3.5 shrink-0 opacity-75" />
          )}
        </button>

        {onAutoOptimize && (
          <button
            type="button"
            data-testid={characterId ? `drift-autoclean-btn-${characterId}` : 'drift-autoclean-btn'}
            disabled={busy}
            onClick={() => void onAutoOptimize()}
            className="h-7 px-2.5 rounded-lg bg-amber-600 hover:bg-amber-500 text-white text-[11px] font-semibold flex items-center gap-1 shadow-sm shrink-0 disabled:opacity-50 transition"
          >
            {busy ? (
              <Loader2 className="w-3 h-3 animate-spin" />
            ) : (
              <Sparkles className="w-3 h-3" />
            )}
            <span>一键优化为抗漂移设定</span>
          </button>
        )}
      </div>

      {/* Compact Chips Row (always visible so users see WHICH phrase triggered) */}
      <div className="flex items-center gap-1.5 flex-wrap">
        {warnings.map((w) => (
          <button
            key={`${w.code}-${w.matched_text}`}
            type="button"
            onClick={() => setExpanded(true)}
            className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md bg-black/15 dark:bg-black/25 text-[10.5px] font-medium hover:opacity-90 transition"
            title={w.reason}
          >
            <span>「{w.matched_text}」</span>
          </button>
        ))}
        {!expanded && (
          <button
            type="button"
            onClick={() => setExpanded(true)}
            className="text-[10.5px] underline opacity-85 hover:opacity-100"
          >
            查看原因与建议
          </button>
        )}
      </div>

      {/* Plain-Chinese Explanation Drawer */}
      {expanded && (
        <div className="space-y-1.5 pt-1 border-t border-current/15 text-[11px] leading-relaxed">
          {warnings.map((w) => (
            <div
              key={`detail-${w.code}-${w.matched_text}`}
              className="rounded-lg bg-studio-panel/85 text-studio-text p-2 space-y-1 border border-studio-border"
            >
              <div className="font-semibold text-studio-text flex items-center justify-between gap-2">
                <span>{w.title}</span>
                <span className="text-[10px] font-mono text-studio-muted shrink-0">
                  命中：「{w.matched_text}」
                </span>
              </div>
              <div className="text-studio-secondary">
                <span className="font-semibold text-amber-500">为什么会漂移：</span>
                {w.reason}
              </div>
              <div className="text-studio-secondary">
                <span className="font-semibold text-emerald-500">建议改法：</span>
                {w.suggestion}
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
};
