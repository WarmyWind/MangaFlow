import type { RedrawLayoutMode } from '../../types/studio';
import React, { useEffect, useState } from 'react';
import {
  AlertTriangle,
  ArrowRight,
  Code2,
  Dices,
  LayoutGrid,
  Loader2,
  MessageSquarePlus,
  Play,
  Plus,
  Save,
  Sparkles,
  Trash2,
  Wand2,
} from 'lucide-react';
import { studioApi } from '../../api/client';
import { DirectorChipsCard } from '../DirectorChipsCard';
import { formatProviderLabel, normalizeProviderId } from '../../utils/formatters';
import type {
  BubbleKind,
  DirectorChipsCatalog,
  PipelinePageSnapshot,
  PipelinePanelSnapshot,
  PipelineStatusPayload,
  PipelineTextOverlay,
  StudioMode,
} from '../../types/studio';

const PANEL_ROLE_ZH_MAP: Record<string, string> = {
  establishing: '远景建立',
  full: '全身镜头',
  medium: '中景对话',
  closeup: '情绪特写',
  impact: '冲击高潮',
  insert: '细节插入',
  scenery: '空镜呼吸',
  cover: '扉页封面',
};

function computeCleanAspectRatio(w: number, h: number, fallback?: string): string {
  const nw = Math.max(1, Math.round(Number(w) || 0));
  const nh = Math.max(1, Math.round(Number(h) || 0));
  if (!nw || !nh) return fallback || '1:1';
  const gcd = (a: number, b: number): number => (b === 0 ? a : gcd(b, a % b));
  const d = gcd(nw, nh);
  const rw = Math.round(nw / d);
  const rh = Math.round(nh / d);
  if (rw <= 24 && rh <= 24) return `${rw}:${rh}`;
  const ratio = nw / nh;
  return ratio >= 1 ? `${ratio.toFixed(1)}:1` : `1:${(1 / ratio).toFixed(1)}`;
}

const PANEL_ROLES = [
  { id: 'establishing', label: '远景建立 (establishing)' },
  { id: 'full', label: '全身镜 (full)' },
  { id: 'medium', label: '中景对话 (medium)' },
  { id: 'closeup', label: '特写情绪 (closeup)' },
  { id: 'impact', label: '冲击高潮 (impact)' },
  { id: 'insert', label: '细节插入 (insert)' },
  { id: 'scenery', label: '纯景空镜 (scenery)' },
  { id: 'cover', label: '扉页封面 (cover)' },
];

const BUBBLE_KINDS: { id: BubbleKind; label: string }[] = [
  { id: 'speech', label: '对白' },
  { id: 'shout', label: '呐喊' },
  { id: 'thought', label: '内心' },
  { id: 'whisper', label: '低语' },
  { id: 'narration', label: '旁白' },
  { id: 'sfx', label: '拟声' },
  { id: 'title', label: '标题' },
];

// ============================================================================
// STEP 3: 分镜脚本与版面规划 (Plan-Only + Interactive SVG Blueprint + Beat Editor)
// ============================================================================

interface StepStoryboardStudioProps {
  status: PipelineStatusPayload;
  studioMode?: StudioMode;
  onRefresh: () => Promise<void>;
  onNextStep: () => void;
  onToast: (msg: string, kind?: 'info' | 'success' | 'error') => void;
}

export const StepStoryboardStudio: React.FC<StepStoryboardStudioProps> = ({
  status,
  studioMode = 'pro',
  onRefresh,
  onNextStep,
  onToast,
}) => {
  const isEasy = studioMode === 'easy';
  const [planPagesCount, setPlanPagesCount] = useState<number>(Math.max(1, status.pages.length || 2));
  const [pacingMode, setPacingMode] = useState<'auto' | 'balanced' | 'lyrical' | 'action'>('auto');
  const [includeCover, setIncludeCover] = useState<boolean>(false);
  const [redrawMode, setRedrawMode] = useState<string>('auto');
  const [redrawLayoutMode, setRedrawLayoutMode] = useState<RedrawLayoutMode>('preserve');
  const [panelsPerPage, setPanelsPerPage] = useState(4);
  const [selectedPageNum, setSelectedPageNum] = useState<number>(status.pages[0]?.page || 1);
  const [activePanelId, setActivePanelId] = useState<string>('');
  const [busyKey, setBusyKey] = useState<string>('');

  // Editable draft for the currently selected page
  const [draftTemplateId, setDraftTemplateId] = useState<string>('');
  const [draftSummary, setDraftSummary] = useState<string>('');
  const [draftPanels, setDraftPanels] = useState<PipelinePanelSnapshot[]>([]);

  const currentPageObj: PipelinePageSnapshot | undefined =
    status.pages.find((p) => p.page === selectedPageNum) || status.pages[0];

  useEffect(() => {
    if (currentPageObj) {
      setSelectedPageNum(currentPageObj.page);
      setDraftTemplateId(currentPageObj.template_id);
      setDraftSummary(currentPageObj.summary);
      setDraftPanels(currentPageObj.panels.map((p) => ({ ...p, texts: [...(p.texts || [])] })));
      if (!activePanelId || !currentPageObj.panels.some((p) => p.id === activePanelId)) {
        setActivePanelId(currentPageObj.panels[0]?.id || '');
      }
    } else {
      setDraftPanels([]);
    }
  }, [currentPageObj]);

  const handlePlan = async (append: boolean) => {
    setBusyKey(append ? 'append' : 'plan');
    try {
      await studioApi.pipelinePlanStoryboard(status.project_id, {
        pages: append ? 1 : planPagesCount,
        pacing_mode: pacingMode,
        include_cover: append ? false : includeCover,
        redraw_mode: redrawMode,
        redraw_layout_mode: redrawLayoutMode,
        panels_per_page: panelsPerPage,
        append,
      });
      await onRefresh();
      onToast(append ? '已追加新页分镜脚本（未生图）' : `已完成 ${planPagesCount} 页分镜与版面规划（未生图）`, 'success');
    } catch (e) {
      onToast(`规划分镜失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
    } finally {
      setBusyKey('');
    }
  };

  const handleSwitchTemplate = async (nextTpl: string) => {
    if (!currentPageObj) return;
    setDraftTemplateId(nextTpl);
    setBusyKey('tpl');
    try {
      await studioApi.pipelineUpdateStoryboardPage(status.project_id, currentPageObj.page, {
        template_id: nextTpl,
        summary: draftSummary,
      });
      await onRefresh();
      onToast(`第 ${currentPageObj.page} 页已切换版面模板 (${nextTpl})`, 'success');
    } catch (e) {
      onToast(`切换模板失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
    } finally {
      setBusyKey('');
    }
  };

  const handleSavePage = async () => {
    if (!currentPageObj) return;
    setBusyKey('save');
    try {
      await studioApi.pipelineUpdateStoryboardPage(status.project_id, currentPageObj.page, {
        template_id: draftTemplateId,
        summary: draftSummary,
        panels: draftPanels.map((p) => ({
          id: p.id,
          role: p.role,
          beat_summary: p.beat_summary,
          character_ids: p.character_ids,
          location_id: p.location_id,
          texts: p.texts,
        })),
      });
      await onRefresh();
      onToast(`已保存第 ${currentPageObj.page} 页分镜脚本与对白`, 'success');
    } catch (e) {
      onToast(`保存分镜失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
    } finally {
      setBusyKey('');
    }
  };

  const updatePanel = (pid: string, patch: Partial<PipelinePanelSnapshot>) => {
    setDraftPanels((prev) => prev.map((p) => (p.id === pid ? { ...p, ...patch } : p)));
  };

  const addDialogue = (pid: string) => {
    setDraftPanels((prev) =>
      prev.map((p) =>
        p.id === pid
          ? {
              ...p,
              texts: [
                ...(p.texts || []),
                {
                  kind: 'speech' as BubbleKind,
                  speaker: status.characters[0]?.name || '',
                  text: '新台词……',
                  reading_order: (p.texts?.length || 0) + 1,
                },
              ],
            }
          : p,
      ),
    );
  };

  const updateDialogue = (pid: string, tIdx: number, patch: Partial<PipelineTextOverlay>) => {
    setDraftPanels((prev) =>
      prev.map((p) =>
        p.id === pid
          ? {
              ...p,
              texts: p.texts.map((t, i) => (i === tIdx ? { ...t, ...patch } : t)),
            }
          : p,
      ),
    );
  };

  const removeDialogue = (pid: string, tIdx: number) => {
    setDraftPanels((prev) =>
      prev.map((p) =>
        p.id === pid ? { ...p, texts: p.texts.filter((_, i) => i !== tIdx) } : p,
      ),
    );
  };

  const pageW = Number(status.style.page_width || 1240);
  const pageH = Number(status.style.page_height || 1754);
  const continuityAlerts = (status.validation_summary?.checks || []).filter(
    (c) => c.category === 'continuity' && c.status !== 'pass',
  );

  return (
    <div data-testid="pipeline-step-storyboard" className="space-y-4">
      {/* Top Action Bar */}
      <div className="rounded-xl bg-studio-panel border border-studio-border p-3 flex items-center justify-between gap-2 flex-wrap">
        <div className="flex items-center gap-2 flex-wrap">
          <div className="flex items-center gap-1.5 bg-studio-surface px-2 py-1 rounded-lg border border-studio-border text-xs">
            <span className="text-studio-muted">页数</span>
            <input
              type="number"
              min={1}
              max={20}
              value={planPagesCount}
              onChange={(e) => setPlanPagesCount(Math.max(1, Math.min(20, parseInt(e.target.value, 10) || 1)))}
              className="studio-input w-12 h-6 px-1.5 text-xs font-mono text-center"
            />
          </div>
          {status.mode === 'manga2manga' ? (
            <>
              <select
                data-testid="storyboard-redraw-mode-select"
                value={redrawMode}
                onChange={(e) => setRedrawMode(e.target.value)}
                className="studio-select h-8 px-2 text-xs"
                title="漫画重绘模式"
              >
                <option value="auto">重绘：智能判断</option>
                <option value="colorize">黑白上色</option>
                <option value="remaster">高精重制</option>
                <option value="monochrome_ink">彩转黑白网点</option>
                <option value="artist_style">跨画风转绘</option>
                <option value="3d_to_2d">3D 转日漫 2D</option>
                <option value="2d_to_3d">2D 转 3D CG</option>
                <option value="genre_shift">题材画风转换</option>
              </select>
              <select
                data-testid="storyboard-layout-mode-select"
                value={redrawLayoutMode}
                onChange={(e) => setRedrawLayoutMode(e.target.value as RedrawLayoutMode)}
                className="studio-select h-8 px-2 text-xs"
                title="漫画构图版面模式"
              >
                <option value="preserve">构图：保留原分格</option>
                <option value="repanel">构图：多帧重排拼页</option>
                <option value="recompose">构图：电影感斜切重构</option>
              </select>
              {redrawLayoutMode !== 'preserve' && (
                <select
                  aria-label="每页格数"
                  data-testid="storyboard-panels-per-page"
                  value={panelsPerPage}
                  onChange={(e) => setPanelsPerPage(Number(e.target.value))}
                  className="studio-select h-8 px-2 text-xs"
                >
                  {[2, 3, 4, 5].map((count) => <option key={count} value={count}>{count} 格/页</option>)}
                </select>
              )}
            </>
          ) : (
            <>
              <select
                data-testid="storyboard-pacing-mode-select"
                value={pacingMode}
                onChange={(e) =>
                  setPacingMode(e.target.value as 'auto' | 'balanced' | 'lyrical' | 'action')
                }
                className="studio-select h-8 px-2 text-xs"
                title="漫画叙事节奏与斜切/留白策略"
              >
                <option value="auto">节奏：随画风智能</option>
                <option value="lyrical">节奏：抒情留白（无字开篇+大场景终幕）</option>
                <option value="balanced">节奏：均衡连载</option>
                <option value="action">节奏：热血疾走（高频斜切）</option>
              </select>
              <label className="flex items-center gap-1.5 text-xs text-studio-secondary cursor-pointer px-1">
                <input
                  type="checkbox"
                  checked={includeCover}
                  onChange={(e) => setIncludeCover(e.target.checked)}
                  className="accent-indigo-500"
                />
                <span>含扉页</span>
              </label>
            </>
          )}
          <button
            type="button"
            data-testid="pipeline-storyboard-plan-btn"
            disabled={Boolean(busyKey)}
            onClick={() => void handlePlan(false)}
            className="h-8 px-3 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-medium flex items-center gap-1.5 shadow-sm disabled:opacity-50"
          >
            {busyKey === 'plan' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Wand2 className="w-3.5 h-3.5" />}
            <span>规划分镜（不生图）</span>
          </button>
          {status.pages.length > 0 && (
            <button
              type="button"
              disabled={Boolean(busyKey)}
              onClick={() => void handlePlan(true)}
              className="h-8 px-2.5 rounded-lg bg-studio-surface hover:bg-studio-hover border border-studio-border text-xs font-medium text-studio-text flex items-center gap-1"
            >
              {busyKey === 'append' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Plus className="w-3.5 h-3.5" />}
              <span>追加 1 页分镜</span>
            </button>
          )}
        </div>

        <div className="flex items-center gap-2">
          {currentPageObj && (
            <button
              type="button"
              data-testid="pipeline-storyboard-save-btn"
              disabled={Boolean(busyKey)}
              onClick={() => void handleSavePage()}
              className="h-8 px-3 rounded-lg studio-soft-indigo-btn text-xs font-medium flex items-center gap-1"
            >
              {busyKey === 'save' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Save className="w-3.5 h-3.5" />}
              <span>保存第 {currentPageObj.page} 页分镜</span>
            </button>
          )}
          <button
            type="button"
            data-testid="storyboard-next-step-btn"
            onClick={onNextStep}
            className="h-8 px-3 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium flex items-center gap-1"
          >
            <span>{isEasy ? '进入出图与质检' : '进入提示词编译'}</span>
            <ArrowRight className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* Page Selector Pills */}
      {status.pages.length > 0 && (
        <div className="flex items-center gap-1.5 flex-wrap">
          {status.pages.map((pg) => (
            <button
              key={pg.page}
              type="button"
              onClick={() => setSelectedPageNum(pg.page)}
              className={`h-7 px-3 rounded-full text-xs font-medium transition ${
                pg.page === currentPageObj?.page
                  ? 'bg-indigo-600 text-white shadow-sm'
                  : 'bg-studio-panel hover:bg-studio-hover border border-studio-border text-studio-secondary hover:text-studio-text'
              }`}
            >
              第 {pg.page} 页 ({pg.total_panels}格)
            </button>
          ))}
        </div>
      )}

      {/* Real-Time Plot & Prop Continuity Guard Banner (catches vanished carried chars & prop drift BEFORE Step 5!) */}
      {continuityAlerts.length > 0 && (
        <div
          data-testid="storyboard-continuity-alert"
          className="rounded-xl bg-amber-500/10 border border-amber-500/35 p-3 space-y-1.5"
        >
          <div className="flex items-center gap-1.5 text-xs font-semibold text-amber-400">
            <AlertTriangle className="w-4 h-4 shrink-0" />
            <span>剧情语义与道具连贯性预检（检测到 {continuityAlerts.length} 处隐患，建议生图前修正）</span>
          </div>
          <div className="space-y-1">
            {continuityAlerts.slice(0, 4).map((chk) => (
              <div key={chk.id} className="text-[11px] text-studio-secondary leading-relaxed">
                <span className="font-semibold text-studio-text">{chk.title}：</span>
                <span>{chk.detail}</span>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Main Split: Left Interactive SVG Wireframe + Right Editable Beat Cards */}
      {!currentPageObj ? (
        <div className="rounded-xl bg-studio-panel border border-dashed border-studio-borderStrong p-12 text-center space-y-2">
          <LayoutGrid className="w-8 h-8 mx-auto text-studio-muted opacity-50" />
          <div className="text-sm font-medium text-studio-text">尚未生成分镜脚本</div>
          <p className="text-xs text-studio-muted">
            点击上方「规划分镜（不生图）」保留当前人设，立即生成可编辑的漫画页面版面与分格脚本。
          </p>
        </div>
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-start">
          {/* Left: Interactive SVG Manga Page Wireframe Blueprint */}
          <div className="lg:col-span-4 rounded-xl bg-studio-panel border border-studio-border p-3.5 space-y-3">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold text-studio-text">版面线框交互预览</span>
              <span className="text-[10.5px] font-mono text-studio-muted">点击格框定位编辑</span>
            </div>

            {/* Accurate SVG Blueprint */}
            <div className="rounded-lg bg-studio-app border border-studio-borderStrong p-3 flex items-center justify-center">
              <svg
                data-testid="storyboard-svg-blueprint"
                viewBox={`0 0 ${pageW} ${pageH}`}
                className="w-full max-w-[270px] h-auto rounded bg-white shadow-paper border border-slate-300"
              >
                {draftPanels.map((pnl) => {
                  const selected = pnl.id === activePanelId;
                  const ptsStr =
                    pnl.polygon && pnl.polygon.length >= 3
                      ? pnl.polygon.map(([x, y]) => `${x},${y}`).join(' ')
                      : `${pnl.rect[0]},${pnl.rect[1]} ${pnl.rect[0] + pnl.rect[2]},${pnl.rect[1]} ${
                          pnl.rect[0] + pnl.rect[2]
                        },${pnl.rect[1] + pnl.rect[3]} ${pnl.rect[0]},${pnl.rect[1] + pnl.rect[3]}`;
                  const cx = pnl.rect[0] + pnl.rect[2] / 2;
                  const cy = pnl.rect[1] + pnl.rect[3] / 2;
                  return (
                    <g
                      key={pnl.id}
                      onClick={() => setActivePanelId(pnl.id)}
                      className="cursor-pointer"
                    >
                      <polygon
                        points={ptsStr}
                        fill={selected ? 'rgba(99, 102, 241, 0.22)' : 'rgba(241, 245, 249, 0.9)'}
                        stroke={selected ? '#4f46e5' : '#1e293b'}
                        strokeWidth={selected ? 16 : 9}
                      />
                      <text
                        x={cx}
                        y={cy - 18}
                        textAnchor="middle"
                        fontSize={52}
                        fontWeight="bold"
                        fill={selected ? '#3730a3' : '#334155'}
                      >
                        #{pnl.index_in_page} {pnl.id}
                      </text>
                      <text
                        x={cx}
                        y={cy + 40}
                        textAnchor="middle"
                        fontSize={36}
                        fill="#64748b"
                      >
                        {PANEL_ROLE_ZH_MAP[pnl.role] || pnl.role} · {pnl.texts?.length || 0}句
                      </text>
                    </g>
                  );
                })}
              </svg>
            </div>

            {/* Template Switcher */}
            <div>
              <label className="text-[11px] font-medium text-studio-secondary block mb-1">
                页面版面模板 ({status.templates.length} 种)
              </label>
              <select
                data-testid="storyboard-template-select"
                value={draftTemplateId}
                onChange={(e) => void handleSwitchTemplate(e.target.value)}
                className="studio-select w-full h-8 px-2 text-xs"
              >
                {!status.templates.some((t) => t.id === draftTemplateId) && (
                  <option value={draftTemplateId}>
                    {draftTemplateId === 'preserve' ? '保留原版面' : draftTemplateId}
                  </option>
                )}
                {status.templates.map((t) => (
                  <option key={t.id} value={t.id}>
                    [{t.panel_count}格] {t.name} ({t.id})
                  </option>
                ))}
              </select>
            </div>

            {/* Source Comic Page Preview (manga2manga mode! BB-QA-R1-13) */}
            {status.mode === 'manga2manga' && currentPageObj.source_page_url && (
              <div className="space-y-1.5">
                <div className="text-[11px] font-medium text-studio-secondary">参考源漫画第 {currentPageObj.page} 页原图</div>
                <div className="rounded-lg bg-studio-app border border-studio-border overflow-hidden">
                  <img
                    src={currentPageObj.source_page_url}
                    alt={`源漫画第 ${currentPageObj.page} 页`}
                    className="w-full max-h-56 object-contain"
                  />
                </div>
              </div>
            )}

            {/* Page Summary */}
            <div>
              <label className="text-[11px] font-medium text-studio-secondary block mb-1">本页剧情摘要</label>
              <textarea
                rows={3}
                value={draftSummary}
                onChange={(e) => setDraftSummary(e.target.value)}
                className="studio-input w-full p-2 text-xs leading-relaxed resize-none"
              />
            </div>
          </div>

          {/* Right: Editable Panel Beat Cards */}
          <div className="lg:col-span-8 space-y-3">
            {draftPanels.map((pnl) => {
              const isSelected = pnl.id === activePanelId;
              return (
                <div
                  key={pnl.id}
                  onClick={() => setActivePanelId(pnl.id)}
                  className={`rounded-xl bg-studio-panel border p-3.5 space-y-3 transition ${
                    isSelected
                      ? 'border-indigo-500 ring-1 ring-indigo-500/30'
                      : 'border-studio-border hover:border-studio-borderStrong'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2 flex-wrap">
                    <div className="flex items-center gap-2">
                      <span className="px-2 py-0.5 rounded studio-badge-indigo text-[11px] font-mono font-semibold">
                        #{pnl.index_in_page} {pnl.id}
                      </span>
                      <select
                        value={pnl.role}
                        onChange={(e) => updatePanel(pnl.id, { role: e.target.value })}
                        className="studio-select h-7 px-2 text-xs"
                      >
                        {PANEL_ROLES.map((r) => (
                          <option key={r.id} value={r.id}>
                            {r.label}
                          </option>
                        ))}
                      </select>
                      <select
                        value={pnl.location_id || ''}
                        onChange={(e) => updatePanel(pnl.id, { location_id: e.target.value || null })}
                        className="studio-select h-7 px-2 text-xs"
                      >
                        <option value="">默认场景</option>
                        {status.locations.map((l) => (
                          <option key={l.id} value={l.id}>
                            场景：{l.name}
                          </option>
                        ))}
                      </select>
                    </div>
                    <span
                      data-testid={`storyboard-panel-ratio-${pnl.id}`}
                      className="text-[10.5px] font-mono text-studio-muted"
                    >
                      {pnl.gen_size[0]}×{pnl.gen_size[1]} ({computeCleanAspectRatio(pnl.gen_size[0], pnl.gen_size[1], pnl.aspect_ratio)})
                    </span>
                  </div>

                  {/* Beat Description */}
                  <div>
                    <label className="text-[10.5px] text-studio-muted block mb-1">画面镜头与动作描述</label>
                    <textarea
                      rows={2}
                      value={pnl.beat_summary}
                      onChange={(e) => updatePanel(pnl.id, { beat_summary: e.target.value })}
                      className="studio-input w-full p-2 text-xs leading-relaxed resize-none"
                    />
                  </div>

                  {/* Character Cast Assignment Chips */}
                  {status.characters.length > 0 && (
                    <div className="flex items-center gap-1.5 flex-wrap">
                      <span className="text-[10.5px] text-studio-muted">出场角色：</span>
                      {status.characters.map((ch) => {
                        const checked = pnl.character_ids.includes(ch.id);
                        return (
                          <button
                            key={ch.id}
                            type="button"
                            onClick={() => {
                              const nextIds = checked
                                ? pnl.character_ids.filter((id) => id !== ch.id)
                                : [...pnl.character_ids, ch.id];
                              updatePanel(pnl.id, { character_ids: nextIds });
                            }}
                            className={`px-2 py-0.5 rounded-full text-[11px] font-medium transition ${
                              checked
                                ? 'bg-indigo-600 text-white'
                                : 'bg-studio-surface border border-studio-border text-studio-secondary hover:text-studio-text'
                            }`}
                          >
                            {ch.name}
                          </button>
                        );
                      })}
                    </div>
                  )}

                  {/* Dialogue Bubbles Editor */}
                  <div className="space-y-1.5 pt-1 border-t border-studio-border">
                    <div className="flex items-center justify-between">
                      <span className="text-[10.5px] font-medium text-studio-secondary">
                        对白 / 旁白 / 拟声词 ({pnl.texts?.length || 0})
                      </span>
                      <button
                        type="button"
                        onClick={() => addDialogue(pnl.id)}
                        className="h-6 px-2 rounded bg-studio-surface hover:bg-studio-hover border border-studio-border text-[10.5px] text-studio-secondary hover:text-studio-text flex items-center gap-1"
                      >
                        <MessageSquarePlus className="w-3 h-3" />
                        <span>添加对白</span>
                      </button>
                    </div>
                    {(pnl.texts || []).map((t, tIdx) => (
                      <div key={tIdx} className="flex items-center gap-1.5">
                        <select
                          value={t.kind}
                          onChange={(e) => updateDialogue(pnl.id, tIdx, { kind: e.target.value as BubbleKind })}
                          className="studio-select h-7 px-1.5 text-[11px] w-16 shrink-0"
                        >
                          {BUBBLE_KINDS.map((bk) => (
                            <option key={bk.id} value={bk.id}>
                              {bk.label}
                            </option>
                          ))}
                        </select>
                        <input
                          type="text"
                          value={t.speaker || ''}
                          onChange={(e) => updateDialogue(pnl.id, tIdx, { speaker: e.target.value })}
                          placeholder="说话人"
                          className="studio-input h-7 px-2 text-[11px] w-20 shrink-0"
                        />
                        <input
                          type="text"
                          value={t.text}
                          onChange={(e) => updateDialogue(pnl.id, tIdx, { text: e.target.value })}
                          placeholder="输入对白/旁白内容…"
                          className="studio-input flex-1 h-7 px-2 text-xs min-w-0"
                        />
                        <button
                          type="button"
                          onClick={() => removeDialogue(pnl.id, tIdx)}
                          className="w-7 h-7 rounded hover:bg-studio-surface flex items-center justify-center text-studio-muted hover:text-rose-500 shrink-0"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    ))}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
};

// ============================================================================
// STEP 4: 双语提示词编译与微调 (Compile Natural + Danbooru + Trial Render)
// ============================================================================

interface StepPromptsStudioProps {
  status: PipelineStatusPayload;
  onRefresh: () => Promise<void>;
  onNextStep: () => void;
  onToast: (msg: string, kind?: 'info' | 'success' | 'error') => void;
}

export const StepPromptsStudio: React.FC<StepPromptsStudioProps> = ({
  status,
  onRefresh,
  onNextStep,
  onToast,
}) => {
  const [pageFilter, setPageFilter] = useState<number | 'all'>('all');
  const defaultProv = normalizeProviderId(status.generation_defaults.provider);
  const defaultArch = String(status.generation_defaults.architecture || 'anima').toLowerCase();
  const preferredMode: 'danbooru' | 'natural' =
    defaultProv !== 'comfyui' || defaultArch === 'moss_image' || defaultArch === 'flux' ? 'natural' : 'danbooru';
  const [promptMode, setPromptMode] = useState<'danbooru' | 'natural'>(preferredMode);
  const [drafts, setDrafts] = useState<
    Record<string, { prompt_danbooru: string; prompt_natural: string; negative_prompt: string; seedStr: string }>
  >({});
  const [busyKey, setBusyKey] = useState<string>('');
  const [directorCatalog, setDirectorCatalog] = useState<DirectorChipsCatalog | null>(null);
  const [openDirectorPanelId, setOpenDirectorPanelId] = useState<string | null>(null);

  useEffect(() => {
    void studioApi.getDirectorChips().then(setDirectorCatalog).catch(() => {});
  }, []);

  useEffect(() => {
    setPromptMode(preferredMode);
  }, [status.project_id, preferredMode]);

  useEffect(() => {
    const map: Record<string, { prompt_danbooru: string; prompt_natural: string; negative_prompt: string; seedStr: string }> = {};
    for (const pg of status.pages) {
      for (const pnl of pg.panels) {
        const sVal = pnl.generation_params?.seed;
        map[pnl.id] = {
          prompt_danbooru: pnl.prompt_danbooru || '',
          prompt_natural: pnl.prompt_natural || '',
          negative_prompt: pnl.negative_prompt || '',
          seedStr: typeof sVal === 'number' && Number.isFinite(sVal) ? String(sVal) : '-1',
        };
      }
    }
    setDrafts(map);
  }, [status.pages]);

  const parseSafeSeed = (raw: string): number => {
    const t = raw.trim();
    if (!t || t === '-') return -1;
    const n = parseInt(t, 10);
    return Number.isFinite(n) ? n : -1;
  };

  const handleCompile = async (page?: number) => {
    setBusyKey(page ? `compile:${page}` : 'compile:all');
    try {
      const res = await studioApi.pipelineCompilePrompts(status.project_id, page ? { page } : {});
      await onRefresh();
      onToast(`已成功编译 ${res.compiled_count} 个分格的双语提示词`, 'success');
    } catch (e) {
      onToast(`编译失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
    } finally {
      setBusyKey('');
    }
  };

  const handleSavePanelPrompt = async (pnl: PipelinePanelSnapshot) => {
    const d = drafts[pnl.id];
    if (!d) return;
    setBusyKey(`save:${pnl.id}`);
    try {
      await studioApi.savePanelParams(status.project_id, pnl.id, {
        ...pnl.generation_params,
        prompt_danbooru: d.prompt_danbooru,
        prompt_natural: d.prompt_natural,
        negative_prompt: d.negative_prompt,
        seed: parseSafeSeed(d.seedStr),
      });
      await onRefresh();
      onToast(`已保存分格 ${pnl.id} 提示词与种子参数`, 'success');
    } catch (e) {
      onToast(`保存失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
    } finally {
      setBusyKey('');
    }
  };

  const handleTrialRender = async (pnl: PipelinePanelSnapshot) => {
    const d = drafts[pnl.id];
    setBusyKey(`trial:${pnl.id}`);
    try {
      const res = await studioApi.generatePanel({
        ...pnl.generation_params,
        project_id: status.project_id,
        panel_id: pnl.id,
        mode: 't2i',
        prompt_danbooru: d?.prompt_danbooru ?? pnl.prompt_danbooru,
        prompt_natural: d?.prompt_natural ?? pnl.prompt_natural,
        negative_prompt: d?.negative_prompt ?? pnl.negative_prompt,
        seed: d ? parseSafeSeed(d.seedStr) : pnl.generation_params.seed,
      });
      await onRefresh();
      onToast(`分格 ${pnl.id} 单格试画完成 (seed=${res.seed})`, 'success');
    } catch (e) {
      onToast(`试画失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
    } finally {
      setBusyKey('');
    }
  };

  const visiblePanels = status.pages
    .filter((pg) => pageFilter === 'all' || pg.page === pageFilter)
    .flatMap((pg) => pg.panels);

  return (
    <div data-testid="pipeline-step-prompts" className="space-y-4">
      {/* Action Bar */}
      <div className="rounded-xl bg-studio-panel border border-studio-border p-3 flex items-center justify-between gap-2 flex-wrap">
        <div className="flex items-center gap-2 flex-wrap">
          <button
            type="button"
            data-testid="pipeline-prompts-compile-all-btn"
            disabled={Boolean(busyKey) || status.pages.length === 0}
            onClick={() => void handleCompile()}
            className="h-8 px-3 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-medium flex items-center gap-1.5 shadow-sm disabled:opacity-50"
          >
            {busyKey === 'compile:all' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Code2 className="w-3.5 h-3.5" />}
            <span>一键编译全工程提示词</span>
          </button>

          {pageFilter !== 'all' && (
            <button
              type="button"
              disabled={Boolean(busyKey)}
              onClick={() => void handleCompile(pageFilter)}
              className="h-8 px-2.5 rounded-lg studio-soft-indigo-btn text-xs font-medium flex items-center gap-1"
            >
              <Sparkles className="w-3.5 h-3.5" />
              <span>仅编译第 {pageFilter} 页</span>
            </button>
          )}

          <div className="flex bg-studio-surface p-0.5 rounded-lg border border-studio-border text-xs">
            <button
              type="button"
              onClick={() => setPromptMode('danbooru')}
              className={`px-2.5 py-1 rounded-md font-medium ${
                promptMode === 'danbooru' ? 'bg-indigo-600 text-white' : 'text-studio-secondary'
              }`}
            >
              Danbooru 标签
            </button>
            <button
              type="button"
              onClick={() => setPromptMode('natural')}
              className={`px-2.5 py-1 rounded-md font-medium ${
                promptMode === 'natural' ? 'bg-indigo-600 text-white' : 'text-studio-secondary'
              }`}
            >
              自然语言 Prompt
            </button>
          </div>
        </div>

        <button
          type="button"
          onClick={onNextStep}
          className="h-8 px-3 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium flex items-center gap-1"
        >
          <span>进入逐格绘制</span>
          <ArrowRight className="w-3.5 h-3.5" />
        </button>
      </div>

      {/* Page Filter Pills */}
      {status.pages.length > 1 && (
        <div className="flex items-center gap-1.5 flex-wrap">
          <button
            type="button"
            onClick={() => setPageFilter('all')}
            className={`h-7 px-3 rounded-full text-xs font-medium ${
              pageFilter === 'all'
                ? 'bg-indigo-600 text-white'
                : 'bg-studio-panel border border-studio-border text-studio-secondary'
            }`}
          >
            全部页面
          </button>
          {status.pages.map((pg) => (
            <button
              key={pg.page}
              type="button"
              onClick={() => setPageFilter(pg.page)}
              className={`h-7 px-3 rounded-full text-xs font-medium ${
                pageFilter === pg.page
                  ? 'bg-indigo-600 text-white'
                  : 'bg-studio-panel border border-studio-border text-studio-secondary'
              }`}
            >
              第 {pg.page} 页
            </button>
          ))}
        </div>
      )}

      {/* Per-Panel Prompt Cards */}
      {visiblePanels.length === 0 ? (
        <div className="rounded-xl bg-studio-panel border border-dashed border-studio-borderStrong p-10 text-center text-xs text-studio-muted">
          请先在步骤 3 规划分镜页面，再来编译与精调双语提示词。
        </div>
      ) : (
        <div className="grid grid-cols-1 xl:grid-cols-2 gap-3">
          {visiblePanels.map((pnl) => {
            const d = drafts[pnl.id] || {
              prompt_danbooru: pnl.prompt_danbooru,
              prompt_natural: pnl.prompt_natural,
              negative_prompt: pnl.negative_prompt,
              seedStr: String(pnl.generation_params?.seed ?? -1),
            };
            const gp = pnl.generation_params;
            const normProv = normalizeProviderId(gp.provider);
            const metaText =
              normProv === 'external_api'
                ? `${formatProviderLabel(normProv)} · ${gp.model || 'gemini-3.1-flash-image'}`
                : `ComfyUI (${gp.architecture || 'anima'}) · ${gp.steps}步 · CFG ${gp.cfg} · LoRA×${(gp.loras || []).length}`;
            return (
              <div
                key={pnl.id}
                className="rounded-xl bg-studio-panel border border-studio-border p-3.5 space-y-2.5"
              >
                <div className="flex items-center justify-between gap-2 flex-wrap">
                  <div className="flex items-center gap-2">
                    <span className="px-2 py-0.5 rounded studio-badge-indigo text-[11px] font-mono font-semibold">
                      P{pnl.page} · {pnl.id}
                    </span>
                    <span className="text-[11px] text-studio-muted truncate max-w-[200px]">
                      {pnl.beat_summary || pnl.role}
                    </span>
                  </div>
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      onClick={() =>
                        setOpenDirectorPanelId((prev) => (prev === pnl.id ? null : pnl.id))
                      }
                      className="h-6 px-2 rounded studio-soft-indigo-btn text-[10.5px] font-medium flex items-center gap-1"
                    >
                      <Wand2 className="w-3 h-3" />
                      <span>{openDirectorPanelId === pnl.id ? '收起导演标签' : '镜头导演标签'}</span>
                    </button>
                    <div className="text-[10.5px] font-mono text-studio-muted">{metaText}</div>
                  </div>
                </div>

                {openDirectorPanelId === pnl.id && (
                  <DirectorChipsCard
                    panelId={pnl.id}
                    catalog={directorCatalog}
                    initialChips={gp.director_chips || []}
                    busy={busyKey === `chips:${pnl.id}`}
                    compact
                    onApplyChips={async (pid, chips) => {
                      setBusyKey(`chips:${pid}`);
                      try {
                        const res = await studioApi.applyPanelDirectorChips(status.project_id, pid, chips);
                        setDrafts((prev) => ({
                          ...prev,
                          [pid]: {
                            ...(prev[pid] || d),
                            prompt_natural: res.prompt_natural || d.prompt_natural,
                            prompt_danbooru: res.prompt_danbooru || d.prompt_danbooru,
                          },
                        }));
                        await onRefresh();
                        onToast(`已写入 ${pid} 镜头与情绪导演标签`, 'success');
                      } catch (e) {
                        onToast(`写入导演标签失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
                      } finally {
                        setBusyKey('');
                      }
                    }}
                  />
                )}

                <div>
                  <label className="text-[10.5px] text-studio-muted block mb-1">
                    {promptMode === 'danbooru' ? '正向提示词 (Danbooru)' : '正向提示词 (Natural Language)'}
                  </label>
                  <textarea
                    rows={4}
                    value={promptMode === 'danbooru' ? d.prompt_danbooru : d.prompt_natural}
                    onChange={(e) =>
                      setDrafts((prev) => ({
                        ...prev,
                        [pnl.id]: {
                          ...d,
                          [promptMode === 'danbooru' ? 'prompt_danbooru' : 'prompt_natural']: e.target.value,
                        },
                      }))
                    }
                    className="studio-input w-full p-2 text-[11px] font-mono leading-relaxed resize-y"
                  />
                </div>

                <div>
                  <label className="text-[10.5px] text-studio-muted block mb-1">负向提示词 (Negative)</label>
                  <textarea
                    rows={2}
                    value={d.negative_prompt}
                    onChange={(e) =>
                      setDrafts((prev) => ({
                        ...prev,
                        [pnl.id]: { ...d, negative_prompt: e.target.value },
                      }))
                    }
                    className="studio-input w-full p-2 text-[11px] font-mono leading-relaxed resize-none"
                  />
                </div>

                <div className="flex items-center justify-between gap-2 flex-wrap pt-1">
                  <div className="flex items-center gap-2">
                    {pnl.image_url ? (
                      <span className="text-[10.5px] studio-badge-emerald px-2 py-0.5 rounded">已有底图</span>
                    ) : (
                      <span className="text-[10.5px] text-studio-muted">待绘制</span>
                    )}
                    <div className="flex items-center gap-1">
                      <span className="text-[10.5px] text-studio-muted">种子</span>
                      <input
                        type="text"
                        inputMode="numeric"
                        data-testid={`prompt-seed-input-${pnl.id}`}
                        value={d.seedStr}
                        onChange={(e) =>
                          setDrafts((prev) => ({
                            ...prev,
                            [pnl.id]: { ...d, seedStr: e.target.value },
                          }))
                        }
                        className="studio-input w-24 h-6 px-1.5 text-[11px] font-mono"
                        title="固定生成种子 (-1 为随机)"
                      />
                      <button
                        type="button"
                        title="重置为随机种子 (-1)"
                        onClick={() =>
                          setDrafts((prev) => ({
                            ...prev,
                            [pnl.id]: { ...d, seedStr: '-1' },
                          }))
                        }
                        className="h-6 px-1.5 rounded bg-studio-surface hover:bg-studio-hover border border-studio-border text-studio-muted hover:text-studio-text"
                      >
                        <Dices className="w-3 h-3" />
                      </button>
                    </div>
                  </div>
                  <div className="flex items-center gap-1.5">
                    <button
                      type="button"
                      data-testid={`prompt-save-btn-${pnl.id}`}
                      disabled={Boolean(busyKey)}
                      onClick={() => void handleSavePanelPrompt(pnl)}
                      className="h-7 px-2.5 rounded-md bg-studio-surface hover:bg-studio-hover border border-studio-border text-[11px] font-medium text-studio-text flex items-center gap-1"
                    >
                      {busyKey === `save:${pnl.id}` ? <Loader2 className="w-3 h-3 animate-spin" /> : <Save className="w-3 h-3" />}
                      <span>保存</span>
                    </button>
                    <button
                      type="button"
                      disabled={Boolean(busyKey)}
                      onClick={() => void handleTrialRender(pnl)}
                      className="h-7 px-2.5 rounded-md studio-soft-indigo-btn text-[11px] font-medium flex items-center gap-1"
                    >
                      {busyKey === `trial:${pnl.id}` ? <Loader2 className="w-3 h-3 animate-spin" /> : <Play className="w-3 h-3" />}
                      <span>立即单格试画</span>
                    </button>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
};
