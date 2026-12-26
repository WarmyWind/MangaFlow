import React, { useEffect, useState } from 'react';
import { ArrowLeft, ArrowRight, Check, Compass, X } from 'lucide-react';

interface SpotlightTourOverlayProps {
  open: boolean;
  toolsCount?: number;
  onClose: () => void;
  onFinish: () => void;
}

interface TourStop {
  id: string;
  selector: string;
  fallbackSelector?: string;
  title: string;
  body: string;
  badge: string;
}

const TOUR_STOPS: TourStop[] = [
  {
    id: 'mode',
    selector: '[data-testid="studio-mode-toggle"]',
    title: '1. 新手 ↔ 专业模式一键无缝切换',
    body: '默认「新手模式」隐藏所有底层扩散参数（CFG/采样器/LoRA），只需选画风和粘贴小说即可开始画漫画；随时点「专业」即可解锁全参数精修与 99 个 MCP 命令工具。',
    badge: '双模式引擎',
  },
  {
    id: 'journey',
    selector: '[data-testid="workspace-mode-pipeline"]',
    title: '2. 5 步向导式漫画创作流程',
    body: '点击「5步引导」可一步步把关：导入小说选漫画画风 → 确认角色抗漂移体检 → 预览分镜节奏 → 实时出图与四维质检 → 气泡微调与多格式发布！',
    badge: '零门槛画漫画',
  },
  {
    id: 'qa',
    selector: '[data-testid="page-qa-health-bar"]',
    fallbackSelector: '[data-testid="hero-generate-btn"]',
    title: '3. 全页四维 AI 质检 & 一键定向修复',
    body: '随时体检每页的「面部 / 全身关节 / 服饰道具 / 场景光影」四维健康分；发现问题点「AI 一键定向修复」，还可用滑块前后对比并随时无损回滚！按 G 看全书分镜墙、按 R 开人设对照板。',
    badge: '商业零穿帮',
  },
  {
    id: 'export',
    selector: '[data-testid="open-export-modal-btn"]',
    fallbackSelector: '[data-testid="hero-generate-btn"]',
    title: '4. 多格式商业出版发布中心',
    body: '成品一键导出：动态漫画视频 (MP4 + AI配音)、高清印刷 PDF、手机条漫长图 (Webtoon PNG)、电子漫画包 (CBZ) 与离线动态漫画 HTML5！',
    badge: '全渠道发布',
  },
];

export const SpotlightTourOverlay: React.FC<SpotlightTourOverlayProps> = ({
  open,
  toolsCount,
  onClose,
  onFinish,
}) => {
  const [stepIdx, setStepIdx] = useState(0);
  const [rect, setRect] = useState<{ left: number; top: number; width: number; height: number } | null>(null);

  const stops = React.useMemo(() => {
    const count = toolsCount || 99;
    return TOUR_STOPS.map((s) =>
      s.id === 'mode'
        ? {
            ...s,
            body: `默认「新手模式」隐藏所有底层扩散参数（CFG/采样器/LoRA），只需选画风和粘贴小说即可开始画漫画；随时点「专业」即可解锁全参数精修与 ${count} 个 MCP 命令工具。`,
          }
        : s,
    );
  }, [toolsCount]);

  useEffect(() => {
    if (open) setStepIdx(0);
  }, [open]);

  const stop = stops[stepIdx] || stops[0];

  useEffect(() => {
    if (!open) return;
    const measure = () => {
      const el =
        (document.querySelector(stop.selector) as HTMLElement | null) ||
        (stop.fallbackSelector ? (document.querySelector(stop.fallbackSelector) as HTMLElement | null) : null);
      if (el) {
        const r = el.getBoundingClientRect();
        setRect({ left: r.left, top: r.top, width: r.width, height: r.height });
      } else {
        setRect(null);
      }
    };
    measure();
    window.addEventListener('resize', measure);
    const t = window.setTimeout(measure, 120);
    return () => {
      window.removeEventListener('resize', measure);
      window.clearTimeout(t);
    };
  }, [open, stop.selector, stop.fallbackSelector]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        e.stopPropagation();
        onClose();
      }
    };
    window.addEventListener('keydown', onKey, true);
    return () => window.removeEventListener('keydown', onKey, true);
  }, [open, onClose]);

  if (!open) return null;

  const vw = typeof window !== 'undefined' ? window.innerWidth : 1440;
  const vh = typeof window !== 'undefined' ? window.innerHeight : 900;
  const cardW = 368;
  const cardLeft = rect
    ? Math.max(16, Math.min(vw - cardW - 16, rect.left + rect.width / 2 - cardW / 2))
    : Math.max(16, (vw - cardW) / 2);
  const cardTop = rect
    ? Math.min(vh - 230, rect.top + rect.height + 14)
    : Math.max(80, vh / 2 - 110);

  return (
    <>
      {/* Non-blocking glowing spotlight ring over target element */}
      {rect && (
        <div
          data-testid="spotlight-tour-ring"
          className="fixed z-[78] pointer-events-none rounded-xl border-2 border-indigo-400 shadow-[0_0_0_4px_rgba(99,102,241,0.28),0_0_24px_rgba(99,102,241,0.55)] transition-all duration-200"
          style={{
            left: rect.left - 4,
            top: rect.top - 4,
            width: rect.width + 8,
            height: rect.height + 8,
          }}
        />
      )}

      {/* Non-blocking Floating Spotlight Card */}
      <div
        data-testid="spotlight-tour-card"
        style={{ left: cardLeft, top: cardTop, width: cardW }}
        className="fixed z-[79] rounded-2xl bg-studio-panel border border-indigo-500/60 shadow-2xl p-4 space-y-3 transition-all duration-200"
      >
        <div className="flex items-start justify-between gap-2">
          <div className="flex items-center gap-2">
            <span className="w-7 h-7 rounded-lg studio-badge-indigo flex items-center justify-center shrink-0">
              <Compass className="w-4 h-4" />
            </span>
            <div>
              <div className="flex items-center gap-1.5">
                <span className="px-1.5 py-0.5 rounded studio-badge-emerald text-[9.5px] font-semibold">
                  {stop.badge}
                </span>
                <span className="text-[10.5px] font-mono text-studio-muted">
                  {stepIdx + 1} / {TOUR_STOPS.length}
                </span>
              </div>
              <h3 className="text-xs font-semibold text-studio-text mt-0.5">{stop.title}</h3>
            </div>
          </div>
          <button
            type="button"
            data-testid="spotlight-tour-skip-btn"
            onClick={onClose}
            title="跳过引导 (Esc)"
            className="w-6 h-6 rounded-md hover:bg-studio-surface flex items-center justify-center text-studio-muted hover:text-studio-text shrink-0"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>

        <p className="text-[11.5px] text-studio-secondary leading-relaxed">{stop.body}</p>

        {/* Progress Dots + Navigation */}
        <div className="flex items-center justify-between pt-1 border-t border-studio-border">
          <div className="flex items-center gap-1">
            {TOUR_STOPS.map((s, idx) => (
              <button
                key={s.id}
                type="button"
                onClick={() => setStepIdx(idx)}
                className={`h-1.5 rounded-full transition-all ${
                  idx === stepIdx ? 'w-5 bg-indigo-500' : 'w-1.5 bg-studio-borderStrong hover:bg-studio-muted'
                }`}
              />
            ))}
          </div>

          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={onClose}
              className="h-7 px-2 rounded-md text-[11px] text-studio-muted hover:text-studio-text transition"
            >
              跳过
            </button>
            {stepIdx > 0 && (
              <button
                type="button"
                data-testid="spotlight-tour-prev-btn"
                onClick={() => setStepIdx((i) => Math.max(0, i - 1))}
                className="h-7 px-2 rounded-md bg-studio-surface hover:bg-studio-hover border border-studio-border text-[11px] text-studio-text flex items-center gap-1"
              >
                <ArrowLeft className="w-3 h-3" />
                <span>上一步</span>
              </button>
            )}
            {stepIdx < TOUR_STOPS.length - 1 ? (
              <button
                type="button"
                data-testid="spotlight-tour-next-btn"
                onClick={() => setStepIdx((i) => Math.min(TOUR_STOPS.length - 1, i + 1))}
                className="h-7 px-2.5 rounded-md bg-indigo-600 hover:bg-indigo-500 text-white text-[11px] font-semibold flex items-center gap-1 shadow-sm"
              >
                <span>下一步</span>
                <ArrowRight className="w-3 h-3" />
              </button>
            ) : (
              <button
                type="button"
                data-testid="spotlight-tour-finish-btn"
                onClick={onFinish}
                className="h-7 px-3 rounded-md bg-emerald-600 hover:bg-emerald-500 text-white text-[11px] font-semibold flex items-center gap-1 shadow-sm"
              >
                <Check className="w-3 h-3" />
                <span>开始创作</span>
              </button>
            )}
          </div>
        </div>
      </div>
    </>
  );
};
