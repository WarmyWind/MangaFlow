import React, { useCallback, useEffect, useState } from 'react';
import {
  AlertTriangle,
  Anchor,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  ExternalLink,
  Image as ImageIcon,
  Layers,
  Loader2,
  Palette,
  RotateCcw,
  ScanEye,
  ShieldCheck,
  Sparkles,
} from 'lucide-react';
import {
  getStyleLock,
  harmonizeSceneTone,
  polishProject,
  runStyleCoherenceAudit,
  updateStyleLock,
} from '../api/workbench';
import type {
  ProjectDetail,
  QualityGateSummary,
  ScenePanel,
  StyleAnchorCandidate,
  StyleBibleConfig,
  StyleCoherenceAuditResponse,
  StyleLockUpdateRequest,
} from '../types/studio';

interface StyleLockStudioCardProps {
  project: ProjectDetail;
  activePanel: ScenePanel | null;
  currentPage: number;
  isEasy?: boolean;
  styleBible?: StyleBibleConfig | null;
  onStyleBibleChange?: (bible: StyleBibleConfig) => void;
  onJumpToPanel?: (page: number, panelId: string) => void;
  onPageHarmonized?: () => Promise<void> | void;
  onOpenStyleTemplates?: (opts?: { initialTemplateId?: string | null; action?: 'browse' | 'create' | 'save_from_project' }) => void;
  onToast?: (msg: string, kind?: 'info' | 'success' | 'error') => void;
}

const FLAG_LABELS_ZH: Record<string, string> = {
  airbrush_otome_drift: '乙女柔化漂移',
  airbrush_otome_outlier: '柔焦乙女风偏差',
  otome_airbrush_drift: '乙女柔化漂移',
  ref_portrait_mismatch: '人设参考不统一',
  foreground_translucency_bleed: '前景穿透风险',
  translucency_bleed_risk: '前景穿透风险',
  translucency_bleed: '前景穿透风险',
  ghosting_bleed: '前景半透明穿透',
  stripped_negative_prompt: '负向词缺失',
  stripped_neg: '负向词缺失',
  heavy_ink_outlier: '线条过重偏写实',
  heavy_ink_seinen: '线条过重偏写实',
  high_texture_realism: '写实纹理漂移',
  style_realism_drift: '半写实画风漂移',
  skin_tone_drift: '肤色偏暗漂移',
  gender_presentation_drift: '角色性别特征漂移',
  highlight_washout: '墨线洗白淡化',
  pale_wash_outlier: '墨线偏浅淡化',
  watercolor_washout: '水彩过淡失线',
  intra_page_style_jump: '同页画风跳变',
  intra_page_jump: '同页画风跳变',
  style_signature_drift: '画风特征漂移',
  ai_baked_text_or_bubble: '疑似烤字/伪气泡',
  internal_panel_split: '疑似格内分屏',
  corner_watermark_artifact: '角落水印残留',
  source_structure_mismatch: '原图结构偏移',
  monochrome_color_bleed: '黑白串色漂移',
  blank_or_low_entropy_panel: '画面欠细节/过空',
  source_aspect_drift: '画幅比例偏移',
  stacked_inpaint_drift: '多次重绘累积漂移',
  airbrush_outlier: '柔焦过重',
  light_ink_outlier: '墨线过浅',
};

function formatFlagZh(flag: string): string {
  const key = (flag || '').trim().toLowerCase();
  if (FLAG_LABELS_ZH[key]) return FLAG_LABELS_ZH[key];
  if (key.includes('jump')) return '同页画风跳变';
  if (key.includes('signature')) return '画风特征漂移';
  if (key.includes('baked_text') || key.includes('bubble')) return '疑似烤字/伪气泡';
  if (key.includes('split')) return '疑似格内分屏';
  if (key.includes('watermark')) return '角落水印残留';
  if (key.includes('structure')) return '原图结构偏移';
  if (key.includes('color_bleed')) return '黑白串色漂移';
  if (key.includes('blank') || key.includes('entropy')) return '画面欠细节';
  if (key.includes('aspect')) return '画幅比例偏移';
  if (key.includes('airbrush') || key.includes('otome')) return '柔焦乙女漂移';
  if (key.includes('translucen') || key.includes('ghost') || key.includes('bleed')) return '前景穿透风险';
  if (key.includes('neg')) return '负向词缺失';
  if (key.includes('ink')) return '线条粗细跳变';
  if (key.includes('skin') || key.includes('tan')) return '肤色漂移';
  if (key.includes('gender') || key.includes('fem')) return '性别特征漂移';
  if (key.includes('wash') || key.includes('pale')) return '墨线偏浅淡化';
  if (key.includes('ref')) return '参考图画风不一致';
  if (key.includes('real') || key.includes('tex')) return '写实纹理漂移';
  if (key.includes('drift')) return '画风轻微漂移';
  return flag;
}

function derivePanelRelPath(panel: ScenePanel | null): string | null {
  if (!panel) return null;
  const raw = (panel.image_path || '').replace(/\\/g, '/');
  const idx = raw.lastIndexOf('/panels/');
  if (idx >= 0) return raw.slice(idx + 1);
  if (raw.startsWith('panels/')) return raw;
  return `panels/${panel.id}.png`;
}

export const StyleLockStudioCard: React.FC<StyleLockStudioCardProps> = ({
  project,
  activePanel,
  currentPage,
  isEasy = false,
  styleBible: controlledBible,
  onStyleBibleChange,
  onJumpToPanel,
  onPageHarmonized,
  onOpenStyleTemplates,
  onToast,
}) => {
  const [expanded, setExpanded] = useState<boolean>(true);
  const [loading, setLoading] = useState<boolean>(false);
  const [saving, setSaving] = useState<boolean>(false);
  const [auditing, setAuditing] = useState<boolean>(false);
  const [harmonizing, setHarmonizing] = useState<boolean>(false);
  const [polishing, setPolishing] = useState<boolean>(false);
  const [polishHasBackup, setPolishHasBackup] = useState<boolean>(false);
  const [lastQualityGate, setLastQualityGate] = useState<QualityGateSummary | null>(null);
  const [activeTemplateId, setActiveTemplateId] = useState<string>('');
  const [activeTemplateName, setActiveTemplateName] = useState<string>('');

  const [localBible, setLocalBible] = useState<StyleBibleConfig | null>(null);
  const [candidates, setCandidates] = useState<StyleAnchorCandidate[]>([]);
  const [auditReport, setAuditReport] = useState<StyleCoherenceAuditResponse | null>(null);
  const [toneStrength, setToneStrength] = useState<number>(0.22);

  const bible = controlledBible ?? localBible;

  const loadStyleLock = useCallback(async () => {
    setLoading(true);
    try {
      const res = await getStyleLock(project.id);
      if (res?.style_bible) {
        setLocalBible(res.style_bible);
        onStyleBibleChange?.(res.style_bible);
        if (typeof res.style_bible.harmonize_scene_tone_strength === 'number') {
          setToneStrength(
            Math.max(0, Math.min(0.45, res.style_bible.harmonize_scene_tone_strength)),
          );
        }
      }
      setCandidates(res?.candidate_anchors || []);
      setPolishHasBackup(Boolean(res?.polish_has_backup));
      setLastQualityGate(res?.last_quality_gate || null);
      setActiveTemplateId(String(res?.style_template_id || project.style?.style_template_id || ''));
      setActiveTemplateName(String(res?.style_template_name || project.style?.style_template_name || ''));
    } catch {
      // Graceful non-fatal fallback if backend route isn't mounted yet
    } finally {
      setLoading(false);
    }
  }, [onStyleBibleChange, project.id]);

  useEffect(() => {
    setAuditReport(null);
    void loadStyleLock();
  }, [loadStyleLock]);

  const applyPatch = async (patch: StyleLockUpdateRequest, successMsg?: string) => {
    setSaving(true);
    try {
      const res = await updateStyleLock(project.id, patch);
      if (res?.style_bible) {
        setLocalBible(res.style_bible);
        onStyleBibleChange?.(res.style_bible);
        if (typeof res.style_bible.harmonize_scene_tone_strength === 'number') {
          setToneStrength(
            Math.max(0, Math.min(0.45, res.style_bible.harmonize_scene_tone_strength)),
          );
        }
      }
      if (res?.candidate_anchors) setCandidates(res.candidate_anchors);
      if (successMsg) onToast?.(successMsg, 'success');
    } catch (e) {
      onToast?.(`更新画风锁失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
    } finally {
      setSaving(false);
    }
  };

  const handlePinCurrentPanel = () => {
    const relPath = derivePanelRelPath(activePanel);
    if (!relPath || !activePanel) return;
    void applyPatch(
      { master_style_anchor_path: relPath, enable_style_anchor_ref: true },
      `已将 ${activePanel.id} 设为主画风视觉锚点（512px 锁定全本笔触与平涂度）！`,
    );
  };

  const handleAutoPickAnchor = () => {
    void applyPatch(
      { auto_pick_anchor: true, enable_style_anchor_ref: true },
      '已按全本中位平涂度与线条质量自动精选主画风锚点！',
    );
  };

  const handleRunAudit = async () => {
    setAuditing(true);
    try {
      const res = await runStyleCoherenceAudit(project.id);
      setAuditReport(res);
      const p0 = res.summary?.p0_count ?? 0;
      const p1 = res.summary?.p1_count ?? 0;
      onToast?.(
        `全本画风体检完成：一致性 ${Math.round(res.coherence_score)} 分（高优先 ${p0} 格 · 待复核 ${p1} 格）`,
        p0 > 0 ? 'info' : 'success',
      );
    } catch (e) {
      onToast?.(`画风体检失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
    } finally {
      setAuditing(false);
    }
  };

  const handleHarmonize = async (revert: boolean) => {
    setHarmonizing(true);
    try {
      const res = await harmonizeSceneTone(project.id, {
        pages: [currentPage || 1],
        strength: revert ? undefined : toneStrength,
        backup: !revert,
        revert,
      });
      await onPageHarmonized?.();
      onToast?.(
        res.message ||
          (revert
            ? `已撤销还原第 ${currentPage} 页原始色调`
            : `第 ${currentPage} 页同场景色调护线微调完成（已保护黑线与白边）！`),
        'success',
      );
    } catch (e) {
      onToast?.(
        `${revert ? '撤销还原' : '统一色调'}失败: ${e instanceof Error ? e.message : String(e)}`,
        'error',
      );
    } finally {
      setHarmonizing(false);
    }
  };

  const handleCommercialPolish = async (revert: boolean) => {
    setPolishing(true);
    try {
      const res = await polishProject(project.id, {
        pages: [currentPage || 1],
        harmonize_strength: revert ? undefined : toneStrength,
        backup: !revert,
        revert,
        recompose: true,
      });
      setPolishHasBackup(Boolean(res?.has_backup));
      await onPageHarmonized?.();
      onToast?.(
        revert
          ? `已撤销还原第 ${currentPage} 页商业精修（${res.panels_processed} 格）`
          : `第 ${currentPage} 页 0 显存商业精修完成（高光压缩 + 护线调色 + 墨线微对比，共 ${res.panels_processed} 格）！`,
        'success',
      );
    } catch (e) {
      onToast?.(
        `${revert ? '撤销精修' : '商业精修'}失败: ${e instanceof Error ? e.message : String(e)}`,
        'error',
      );
    } finally {
      setPolishing(false);
    }
  };

  const anchorActive = Boolean(bible?.enable_style_anchor_ref && bible?.master_style_anchor_path);
  const sig = bible?.style_signature || null;
  const score = auditReport ? Math.round(auditReport.coherence_score) : null;
  const scoreClass =
    score === null
      ? 'studio-badge-neutral'
      : score >= 88
        ? 'qa-pill-green'
        : score >= 75
          ? 'qa-pill-amber'
          : 'qa-pill-red';

  const warnedRefs = (auditReport?.ref_sheets || []).filter((r) => Boolean(r.style_warning));
  const topOutliers = (auditReport?.outliers || []).slice(0, 8);

  return (
    <section
      id="style-lock-studio-card"
      data-testid="style-lock-studio-card"
      data-glow-card=""
      className="rounded-xl spatial-inspector-card border border-studio-border overflow-hidden"
    >
      {/* Collapsible Header */}
      <button
        type="button"
        data-testid="style-lock-toggle-btn"
        onClick={() => setExpanded((v) => !v)}
        className="w-full px-3 py-2.5 flex items-center justify-between gap-2 hover:bg-studio-hover/40 transition text-left"
      >
        <div className="flex items-center gap-1.5 min-w-0">
          <ShieldCheck className="w-3.5 h-3.5 studio-accent-text shrink-0" />
          <span className="text-xs font-semibold text-studio-text truncate">
            画风一致性总控
          </span>
          <span className="px-1.5 py-0.5 rounded-full studio-badge-indigo text-[9px] font-bold shrink-0">
            Style Lock v2
          </span>
        </div>
        <div className="flex items-center gap-1.5 shrink-0">
          {(loading || saving) && <Loader2 className="w-3 h-3 animate-spin studio-accent-text" />}
          {anchorActive && (
            <span
              data-testid="style-lock-active-pill"
              className="px-1.5 py-0.5 rounded-full studio-badge-emerald text-[9.5px] font-semibold"
            >
              锚点已锁
            </span>
          )}
          {expanded ? (
            <ChevronDown className="w-3.5 h-3.5 text-studio-muted" />
          ) : (
            <ChevronRight className="w-3.5 h-3.5 text-studio-muted" />
          )}
        </div>
      </button>

      {expanded && (
        <div className="px-3 pb-3 pt-1 space-y-3 border-t border-studio-border/60">
          {/* R9: Active Style Template Quick Strip */}
          {onOpenStyleTemplates && (
            <div
              data-testid="style-lock-template-bar"
              className="rounded-lg bg-studio-panel/85 border border-studio-border px-2.5 py-2 flex items-center justify-between gap-2 flex-wrap"
            >
              <div className="min-w-0 flex items-center gap-1.5">
                <Palette className="w-3.5 h-3.5 text-violet-500 shrink-0" />
                <div className="min-w-0">
                  <div className="text-[9.5px] text-studio-muted leading-none">当前画风模板</div>
                  <div className="text-[11px] font-semibold text-studio-text truncate mt-0.5">
                    {activeTemplateName || activeTemplateId || project.style?.name || project.style?.preset || '默认画风预设'}
                  </div>
                </div>
              </div>
              <div className="flex items-center gap-1 shrink-0">
                <button
                  type="button"
                  data-testid="style-lock-switch-template-btn"
                  onClick={() =>
                    onOpenStyleTemplates({
                      initialTemplateId: activeTemplateId || null,
                      action: 'browse',
                    })
                  }
                  className="h-6 px-2 rounded-md studio-soft-indigo-btn text-[10px] font-semibold"
                >
                  切换画风
                </button>
                <button
                  type="button"
                  data-testid="style-lock-save-template-btn"
                  onClick={() => onOpenStyleTemplates({ action: 'save_from_project' })}
                  className="h-6 px-2 rounded-md bg-studio-surface hover:bg-studio-hover border border-studio-border text-[10px] font-medium text-studio-text"
                >
                  存为模板
                </button>
              </div>
            </div>
          )}

          {/* 1. Master Style Anchor Picker */}
          <div data-testid="style-lock-anchor-section" className="space-y-2">
            <div className="flex items-start gap-2.5 rounded-lg bg-studio-panel/85 border border-studio-border p-2">
              <div className="w-12 h-12 rounded-lg bg-studio-app border border-studio-border overflow-hidden shrink-0 flex items-center justify-center relative">
                {bible?.master_style_anchor_url ? (
                  <img
                    data-testid="style-lock-anchor-thumb"
                    src={bible.master_style_anchor_url}
                    alt="主画风视觉锚点"
                    className="w-full h-full object-cover"
                  />
                ) : (
                  <ImageIcon className="w-4 h-4 text-studio-muted" />
                )}
              </div>
              <div className="min-w-0 flex-1 space-y-1">
                <div className="flex items-center justify-between gap-1">
                  <span className="text-[11px] font-semibold text-studio-text flex items-center gap-1 truncate">
                    <Anchor className="w-3 h-3 studio-accent-text shrink-0" />
                    <span>主画风视觉锚点</span>
                  </span>
                  {!isEasy && (
                    <span className="text-[10px] font-mono text-studio-muted shrink-0">
                      {bible?.style_anchor_size || 512}px
                    </span>
                  )}
                </div>
                <div
                  data-testid="style-lock-anchor-path"
                  className="text-[10px] font-mono text-studio-secondary truncate"
                  title={bible?.master_style_anchor_path || '尚未锁定主画风锚点'}
                >
                  {bible?.master_style_anchor_path || '尚未锁定（点下方按钮一键锚定）'}
                </div>
                {sig && (
                  <div
                    data-testid="style-lock-fingerprint-pills"
                    className="flex items-center gap-1 flex-wrap pt-0.5"
                  >
                    {typeof sig.flat_cel === 'number' && (
                      <span className="px-1.5 py-0.5 rounded bg-studio-surface border border-studio-border text-[9px] font-mono text-studio-text">
                        2D平涂度 {Math.round(sig.flat_cel * 100)}%
                      </span>
                    )}
                    {typeof sig.ink_p95 === 'number' && (
                      <span className="px-1.5 py-0.5 rounded bg-studio-surface border border-studio-border text-[9px] font-mono text-studio-text">
                        线条锐度 {sig.ink_p95.toFixed(0)}
                      </span>
                    )}
                    {typeof sig.airbrush === 'number' && (
                      <span className="px-1.5 py-0.5 rounded bg-studio-surface border border-studio-border text-[9px] font-mono text-studio-text">
                        柔和度 {Math.round(sig.airbrush * 100)}%
                      </span>
                    )}
                  </div>
                )}
              </div>
            </div>

            <div className="grid grid-cols-2 gap-1.5">
              <button
                type="button"
                data-testid="style-lock-pin-current-btn"
                disabled={saving || !activePanel}
                onClick={handlePinCurrentPanel}
                className="h-7.5 py-1 px-2 rounded-lg studio-soft-indigo-btn text-[10.5px] font-semibold flex items-center justify-center gap-1 disabled:opacity-45 transition"
              >
                <Anchor className="w-3 h-3 shrink-0" />
                <span className="truncate">设为当前选中分格</span>
              </button>
              <button
                type="button"
                data-testid="style-lock-auto-pick-btn"
                disabled={saving}
                onClick={handleAutoPickAnchor}
                className="h-7.5 py-1 px-2 rounded-lg bg-studio-panel hover:bg-studio-hover border border-studio-border text-[10.5px] font-medium text-studio-text flex items-center justify-center gap-1 disabled:opacity-45 transition"
              >
                <Sparkles className="w-3 h-3 studio-accent-text shrink-0" />
                <span className="truncate">智能推荐锚点</span>
              </button>
            </div>

            {/* Candidate Anchor Quick Pills */}
            {candidates.length > 0 && (
              <div className="flex items-center gap-1 flex-wrap text-[10px]">
                <span className="text-studio-muted shrink-0">精选候选：</span>
                {candidates.slice(0, 4).map((cand) => {
                  const isCurrent = bible?.master_style_anchor_path === cand.rel_path;
                  return (
                    <button
                      key={cand.panel_id}
                      type="button"
                      disabled={saving}
                      onClick={() =>
                        void applyPatch(
                          { master_style_anchor_path: cand.rel_path, enable_style_anchor_ref: true },
                          `已切换主画风锚点为 ${cand.panel_id}`,
                        )
                      }
                      className={`h-5.5 px-1.5 rounded border font-mono transition ${
                        isCurrent
                          ? 'studio-badge-indigo font-semibold'
                          : 'bg-studio-panel hover:bg-studio-hover border-studio-border text-studio-secondary'
                      }`}
                    >
                      {cand.panel_id} ({Math.round(cand.score)})
                    </button>
                  );
                })}
              </div>
            )}
          </div>

          {/* 2. Four Precision Protection Toggles */}
          <div
            data-testid="style-lock-shields-grid"
            className="rounded-lg bg-studio-panel/75 border border-studio-border p-2 space-y-1.5 text-[11px]"
          >
            <label className="flex items-center justify-between gap-2 cursor-pointer">
              <span className="text-studio-text truncate" title="所有生图与局部精修均自动挂载主画风参考图">
                {isEasy ? '全本主画风锁定' : `主画风视觉锚点 (${bible?.style_anchor_size || 512}px)`}
              </span>
              <input
                type="checkbox"
                data-testid="style-lock-toggle-anchor"
                disabled={saving}
                checked={bible?.enable_style_anchor_ref ?? true}
                onChange={(e) =>
                  void applyPatch({ enable_style_anchor_ref: e.target.checked })
                }
                className="accent-indigo-500 rounded shrink-0"
              />
            </label>

            <label className="flex items-center justify-between gap-2 cursor-pointer">
              <span className="text-studio-text truncate" title="自动参考同场景上一张已通过分格，保持光线与氛围连贯">
                {isEasy ? '同场景光线连贯' : `同场景连贯锚点 (${bible?.scene_chain_size || 384}px)`}
              </span>
              <input
                type="checkbox"
                data-testid="style-lock-toggle-chain"
                disabled={saving}
                checked={bible?.enable_scene_chain_ref ?? true}
                onChange={(e) =>
                  void applyPatch({ enable_scene_chain_ref: e.target.checked })
                }
                className="accent-indigo-500 rounded shrink-0"
              />
            </label>

            <label className="flex items-center justify-between gap-2 cursor-pointer">
              <span
                className="text-studio-text truncate"
                title="所有重绘/精修强制合并负向词护盾，锁定男性骨骼感与 2D 平涂，杜绝乙女柔化或写实漂移"
              >
                角色性别与画风防漂移护盾
              </span>
              <input
                type="checkbox"
                data-testid="style-lock-toggle-gender"
                disabled={saving}
                checked={Boolean(
                  (bible?.enforce_gender_shields ?? true) && (bible?.strict_style_lock ?? true),
                )}
                onChange={(e) =>
                  void applyPatch({
                    enforce_gender_shields: e.target.checked,
                    strict_style_lock: e.target.checked,
                  })
                }
                className="accent-indigo-500 rounded shrink-0"
              />
            </label>

            <label className="flex items-center justify-between gap-2 cursor-pointer">
              <span
                className="text-studio-text truncate"
                title="人物核心区强制 100% 不透明，局部重绘自动跳过二次背景虚化，杜绝白发/白衣逆光变透明"
              >
                白衣/逆光防透明核心锁 (BiRefNet 护盾)
              </span>
              <input
                type="checkbox"
                data-testid="style-lock-toggle-birefnet"
                disabled={saving}
                checked={Boolean(
                  (bible?.opaque_core_birefnet_guard ?? true) &&
                    (bible?.auto_skip_bg_dedetail_on_inpaint ?? true),
                )}
                onChange={(e) =>
                  void applyPatch({
                    opaque_core_birefnet_guard: e.target.checked,
                    auto_skip_bg_dedetail_on_inpaint: e.target.checked,
                  })
                }
                className="accent-indigo-500 rounded shrink-0"
              />
            </label>
          </div>

          {/* 3. Full-Book 0-VRAM Style Coherence Audit */}
          <div data-testid="style-lock-audit-section" className="space-y-2">
            <button
              type="button"
              data-testid="style-lock-run-audit-btn"
              disabled={auditing}
              onClick={() => void handleRunAudit()}
              className="w-full h-8 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-semibold flex items-center justify-center gap-1.5 shadow-sm disabled:opacity-50 transition"
            >
              {auditing ? (
                <Loader2 className="w-3.5 h-3.5 animate-spin" />
              ) : (
                <ScanEye className="w-3.5 h-3.5" />
              )}
              <span>{auditing ? '正在执行全本画风扫描…' : '全本画风体检（0显存）'}</span>
            </button>

            {auditReport && (
              <div
                data-testid="style-lock-audit-result"
                className="rounded-lg bg-studio-panel border border-studio-border p-2.5 space-y-2"
              >
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-1.5">
                    <span
                      data-testid="style-lock-coherence-score"
                      className={`px-2 py-0.5 rounded-full text-[11px] font-bold font-mono ${scoreClass}`}
                    >
                      一致性 {score} 分
                    </span>
                    <span className="text-[10px] text-studio-muted font-mono">
                      共 {auditReport.panel_count} 格
                    </span>
                  </div>
                  <span className="text-[10px] font-mono text-studio-secondary">
                    高优先 {auditReport.summary?.p0_count ?? 0} · 待复核 {auditReport.summary?.p1_count ?? 0}
                  </span>
                </div>

                {/* Ref-Sheet Style Variance Warnings */}
                {warnedRefs.length > 0 && (
                  <div
                    data-testid="style-lock-ref-warnings"
                    className="rounded-md studio-badge-amber px-2 py-1.5 space-y-1 text-[10px]"
                  >
                    <div className="font-semibold flex items-center gap-1">
                      <AlertTriangle className="w-3 h-3 shrink-0" />
                      <span>检测到人设参考图画风差异（建议统一）</span>
                    </div>
                    <div className="flex items-center gap-1 flex-wrap">
                      {warnedRefs.map((ref) => (
                        <span
                          key={ref.name}
                          className="px-1.5 py-0.5 rounded bg-black/15 font-mono text-[9.5px]"
                        >
                          {ref.name} · {formatFlagZh(ref.style_warning || '')}
                        </span>
                      ))}
                    </div>
                  </div>
                )}

                {/* Clickable Top Drift Outliers Strip */}
                {topOutliers.length > 0 ? (
                  <div data-testid="style-lock-outliers-list" className="space-y-1.5">
                    <div className="text-[10px] font-semibold text-studio-secondary">
                      画风漂移待修列表（点击直达分格）
                    </div>
                    <div className="max-h-[168px] overflow-y-auto studio-scroll space-y-1 pr-0.5">
                      {topOutliers.map((o) => {
                        const isP0 = String(o.severity).toUpperCase() === 'P0';
                        const panelNumber = /^p\d+_(\d+)$/i.exec(o.panel_id)?.[1];
                        return (
                          <button
                            key={o.panel_id}
                            type="button"
                            data-testid={`style-lock-outlier-${o.panel_id}`}
                            onClick={() => onJumpToPanel?.(o.page, o.panel_id)}
                            className="w-full rounded-lg bg-studio-surface hover:bg-studio-hover border border-studio-border p-1.5 flex items-center gap-2 text-left transition"
                          >
                            <div className="w-8 h-8 rounded bg-studio-app border border-studio-border overflow-hidden shrink-0 flex items-center justify-center">
                              {o.thumb_url ? (
                                <img src={o.thumb_url} alt="" className="w-full h-full object-cover" />
                              ) : (
                                <Layers className="w-3.5 h-3.5 text-studio-muted" />
                              )}
                            </div>
                            <div className="min-w-0 flex-1 space-y-0.5">
                              <div className="flex flex-wrap items-center gap-1.5">
                                <span
                                  className={`px-1 py-0.2 rounded text-[12px] whitespace-nowrap font-bold ${
                                    isP0 ? 'studio-badge-rose' : 'studio-badge-amber'
                                  }`}
                                >
                                  {isP0 ? '高优先' : '待复核'}
                                </span>
                                <span className="text-[12px] text-studio-secondary">第 {o.page} 页</span>
                                <span className="text-[12px] font-semibold text-studio-text" title={o.panel_id}>
                                  {panelNumber ? `格 #${panelNumber}` : o.panel_id}
                                </span>
                                <span className="text-[9.5px] font-mono text-studio-muted ml-auto">
                                  {o.drift_sigma.toFixed(2)}σ
                                </span>
                              </div>
                              <div className="flex items-center gap-1 flex-wrap">
                                {(o.flags || []).slice(0, 3).map((fl) => (
                                  <span
                                    key={fl}
                                    className="px-1 py-0.2 rounded bg-studio-panel border border-studio-border text-[9px] text-studio-secondary"
                                  >
                                    {formatFlagZh(fl)}
                                  </span>
                                ))}
                              </div>
                            </div>
                            <ExternalLink className="w-3 h-3 text-studio-muted shrink-0" />
                          </button>
                        );
                      })}
                    </div>
                  </div>
                ) : (
                  <div className="text-[10.5px] studio-emerald-text font-medium flex items-center gap-1">
                    <CheckCircle2 className="w-3.5 h-3.5 shrink-0" />
                    <span>全本画风高度一致，未发现明显漂移分格！</span>
                  </div>
                )}
              </div>
            )}
          </div>

          {/* 4. Ink-Protected CIELAB Scene Tone Harmonizer */}
          <div
            data-testid="style-lock-harmonize-section"
            className="rounded-lg bg-studio-panel/75 border border-studio-border p-2.5 space-y-2"
          >
            <div className="flex items-center justify-between gap-2 text-[11px]">
              <span className="font-semibold text-studio-text flex items-center gap-1">
                <Palette className="w-3.5 h-3.5 studio-accent-text shrink-0" />
                <span>同场景色调护线微调</span>
              </span>
              <span className="font-mono font-semibold text-studio-text">
                {Math.round(toneStrength * 100)}%
              </span>
            </div>
            <input
              type="range"
              data-testid="style-lock-harmonize-slider"
              min={0}
              max={0.45}
              step={0.01}
              value={toneStrength}
              title="保护 L*<28 黑色手绘线条不被淡化"
              onChange={(e) => setToneStrength(Number(e.target.value))}
              className="studio-range w-full"
            />
            <p className="text-[9.5px] text-studio-muted leading-snug">
              可逆式 CIELAB 微调，自动保护 L*&lt;28 黑色手绘线条与高光白边不被淡化。
            </p>
            <div className="grid grid-cols-3 gap-1.5">
              <button
                type="button"
                data-testid="style-lock-harmonize-apply-btn"
                disabled={harmonizing || toneStrength <= 0}
                onClick={() => void handleHarmonize(false)}
                className="col-span-2 h-7.5 py-1 px-2 rounded-lg studio-soft-indigo-btn text-[10.5px] font-semibold flex items-center justify-center gap-1 disabled:opacity-45 transition"
              >
                {harmonizing ? (
                  <Loader2 className="w-3 h-3 animate-spin" />
                ) : (
                  <Palette className="w-3 h-3" />
                )}
                <span>一键统一当前页色调</span>
              </button>
              <button
                type="button"
                data-testid="style-lock-harmonize-revert-btn"
                disabled={harmonizing}
                onClick={() => void handleHarmonize(true)}
                className="h-7.5 py-1 px-2 rounded-lg bg-studio-surface hover:bg-studio-hover border border-studio-border text-[10.5px] font-medium text-studio-secondary hover:text-studio-text flex items-center justify-center gap-1 disabled:opacity-45 transition"
              >
                <RotateCcw className="w-3 h-3" />
                <span>撤销还原</span>
              </button>
            </div>
          </div>

          {/* 5. R5 Commercial Manga Polish (0-VRAM Filmic Roll-Off + Tone + Ink Micro-Contrast) */}
          <div
            data-testid="style-lock-polish-section"
            className="rounded-lg bg-studio-panel/75 border border-studio-border p-2.5 space-y-2"
          >
            <div className="flex items-center justify-between gap-2 text-[11px]">
              <span className="font-semibold text-studio-text flex items-center gap-1">
                <Sparkles className="w-3.5 h-3.5 studio-accent-text shrink-0" />
                <span>商业级精修（0显存）</span>
              </span>
              {polishHasBackup && (
                <span
                  data-testid="style-lock-polish-backup-badge"
                  className="px-1.5 py-0.5 rounded-full studio-badge-emerald text-[9.5px] font-semibold"
                >
                  已留档可还原
                </span>
              )}
            </div>
            <p className="text-[9.5px] text-studio-muted leading-snug">
              高光柔和压缩防洗白、锚点护线统一色调、边缘墨线锐化，自动留档支持一键无损撤销。
            </p>
            <div className="grid grid-cols-3 gap-1.5">
              <button
                type="button"
                data-testid="style-lock-polish-apply-btn"
                disabled={polishing || harmonizing}
                onClick={() => void handleCommercialPolish(false)}
                className="col-span-2 h-7.5 py-1 px-2 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-[10.5px] font-semibold flex items-center justify-center gap-1 disabled:opacity-45 transition"
              >
                {polishing ? (
                  <Loader2 className="w-3 h-3 animate-spin" />
                ) : (
                  <Sparkles className="w-3 h-3" />
                )}
                <span>商业精修</span>
              </button>
              <button
                type="button"
                data-testid="style-lock-polish-revert-btn"
                disabled={polishing || harmonizing}
                onClick={() => void handleCommercialPolish(true)}
                className="h-7.5 py-1 px-2 rounded-lg bg-studio-surface hover:bg-studio-hover border border-studio-border text-[10.5px] font-medium text-studio-secondary hover:text-studio-text flex items-center justify-center gap-1 disabled:opacity-45 transition"
              >
                <RotateCcw className="w-3 h-3" />
                <span>撤销精修</span>
              </button>
            </div>
          </div>

          {/* 6. Persisted Auto Quality Gate Self-Heal Report */}
          {lastQualityGate && (
            <div
              data-testid="style-lock-quality-gate-card"
              className="rounded-lg bg-studio-panel border border-studio-border p-2.5 space-y-1.5"
            >
              <div className="flex items-center justify-between gap-1.5">
                <span className="text-[11px] font-semibold text-studio-text flex items-center gap-1">
                  <ShieldCheck className="w-3.5 h-3.5 studio-accent-text shrink-0" />
                  <span>自动质检自愈战报</span>
                </span>
                <span
                  className={`px-1.5 py-0.5 rounded-full text-[9.5px] font-bold ${
                    lastQualityGate.ready_for_release ? 'qa-pill-green' : 'qa-pill-amber'
                  }`}
                >
                  {lastQualityGate.ready_for_release ? '90+ 达标' : '待复核'}
                </span>
              </div>
              <div className="grid grid-cols-2 gap-1.5 text-[10px] font-mono">
                <div className="rounded bg-studio-surface border border-studio-border px-2 py-1 flex items-center justify-between">
                  <span className="text-studio-muted">VQA</span>
                  <span className="font-semibold text-studio-text">
                    {Math.round(lastQualityGate.before_vqa ?? lastQualityGate.vqa_before ?? 0)}→
                    {Math.round(lastQualityGate.after_vqa ?? lastQualityGate.vqa_after ?? 0)}
                  </span>
                </div>
                <div className="rounded bg-studio-surface border border-studio-border px-2 py-1 flex items-center justify-between">
                  <span className="text-studio-muted">画风锁</span>
                  <span className="font-semibold text-studio-text">
                    {(lastQualityGate.before_sl ?? lastQualityGate.style_before ?? 0).toFixed(1)}→
                    {(lastQualityGate.after_sl ?? lastQualityGate.style_after ?? 0).toFixed(1)}
                  </span>
                </div>
              </div>
              <div className="flex items-center justify-between gap-1.5 text-[9.5px] text-studio-secondary flex-wrap">
                {lastQualityGate.anchor_panel_id && (
                  <span className="font-mono">锚点 {lastQualityGate.anchor_panel_id}</span>
                )}
                <span>
                  自动修复 {(lastQualityGate.repaired_panels || []).length} 格
                  {lastQualityGate.polish_applied && !lastQualityGate.polish_reverted ? ' · 已商业精修' : ''}
                </span>
              </div>
            </div>
          )}
        </div>
      )}
    </section>
  );
};
