import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Cloud,
  CloudRain,
  Flame,
  Image as ImageIcon,
  Loader2,
  Maximize2,
  Move3d,
  ShieldAlert,
  Sparkles,
  Sun,
  X,
  Zap,
} from 'lucide-react';
import { studioApi } from '../api/client';
import { GflowBeatUpgradePanel } from './GflowBeatUpgradePanel';
import { LiquidTabs } from './LiquidTabs';
import {
  LayerDepthMiniPreview,
  inferAtmosphereKind,
  normalizeLivingArchetype,
  type AtmosphereVfxKind,
  type LivingArchetype,
} from './spatial2100';
import type {
  LivingPanelArchetypeId,
  LivingPanelEntry,
  LivingPanelMode,
  PanelLayersResponse,
  ProjectDetail,
  ScenePanel,
} from '../types/studio';

interface LivingPanelCardProps {
  project: ProjectDetail;
  panel: ScenePanel;
  currentPage: number;
  onToast?: (msg: string, kind?: 'info' | 'success' | 'error') => void;
}

export const LIVING_PANEL_PRESETS: {
  id: Exclude<LivingPanelArchetypeId, 'gflow_ai_living'>;
  label: string;
  desc: string;
  icon: React.ReactNode;
}[] = [
  {
    id: 'parallax_dolly',
    label: '2.5D 景深推镜',
    desc: '前景角色与补全背景分层单向缓动推进，零抖动真立体感',
    icon: <Move3d className="w-3 h-3 shrink-0" />,
  },
  {
    id: 'frame_break_pop',
    label: '破格而出',
    desc: '高光主角或招式突破黑色漫格边框，在留白处投射立体阴影',
    icon: <Maximize2 className="w-3 h-3 shrink-0" />,
  },
  {
    id: 'energy_pulse_mask',
    label: '局部能量流光',
    desc: '仅火焰/闪电/全息高光区柔缓呼吸发光，人物脸部与线条纹丝不动',
    icon: <Zap className="w-3 h-3 shrink-0" />,
  },
  {
    id: 'atmosphere_depth',
    label: '景深氛围穿插',
    desc: '雨丝/火星/落雪严格穿行于前景角色背后，绝不遮挡人物五官',
    icon: <CloudRain className="w-3 h-3 shrink-0" />,
  },
  {
    id: 'kinetic_impact',
    label: '一击震撼演出',
    desc: '140ms 单次受击阻尼回弹 + 拟声词炸裂 + 音效卡点，即刻定格余韵',
    icon: <Flame className="w-3 h-3 shrink-0" />,
  },
];

const ATMOSPHERE_FLAVORS: { id: AtmosphereVfxKind; label: string }[] = [
  { id: 'sunset', label: '暮光光束' },
  { id: 'rain', label: '细雨穿插' },
  { id: 'embers', label: '火星余烬' },
  { id: 'sakura', label: '落樱飞雪' },
  { id: 'ash', label: '战烟浮灰' },
];

export const LivingPanelCard: React.FC<LivingPanelCardProps> = ({
  project,
  panel,
  currentPage,
  onToast,
}) => {
  const [entry, setEntry] = useState<LivingPanelEntry | null>(null);
  const [isAutoHero, setIsAutoHero] = useState<boolean>(false);
  const [saving, setSaving] = useState<boolean>(false);
  const [layersInfo, setLayersInfo] = useState<PanelLayersResponse | null>(null);
  const [splittingLayers, setSplittingLayers] = useState<boolean>(false);
  const [gflowModalOpen, setGflowModalOpen] = useState<boolean>(false);
  const fetchedLayersKeyRef = useRef<string>('');

  const loadEntry = useCallback(async () => {
    try {
      const res = await studioApi.listLivingPanels(project.id);
      const found = res.panels?.[panel.id] || null;
      setEntry(found);
      setIsAutoHero(Boolean(res.auto_hero_panels?.includes(panel.id)));
      setLayersInfo((prev) => {
        if (prev && prev.panel_id === panel.id) return prev;
        if (found?.bg_url && found?.fg_url) {
          return {
            panel_id: panel.id,
            bg_url: found.bg_url,
            fg_url: found.fg_url,
            glow_mask_url: found.glow_mask_url,
            cached: true,
          };
        }
        return null;
      });
    } catch {
      // silent fallback
    }
  }, [panel.id, project.id]);

  useEffect(() => {
    fetchedLayersKeyRef.current = '';
    setEntry(null);
    setLayersInfo(null);
    void loadEntry();
  }, [loadEntry, panel.id, project.id]);

  const activeMode: LivingPanelMode = entry?.mode || 'static';
  const normalizedPreset: LivingArchetype = normalizeLivingArchetype(entry?.archetype || entry?.preset);
  const activePreset: Exclude<LivingPanelArchetypeId, 'gflow_ai_living'> =
    normalizedPreset === 'frame_break_pop' ||
    normalizedPreset === 'energy_pulse_mask' ||
    normalizedPreset === 'atmosphere_depth' ||
    normalizedPreset === 'kinetic_impact'
      ? normalizedPreset
      : 'parallax_dolly';
  const activeAtmosphere: AtmosphereVfxKind = inferAtmosphereKind(entry?.atmosphere, entry?.preset);
  const activeIntensity = typeof entry?.intensity === 'number' ? entry.intensity : 0.72;

  const commitLivingState = async (
    mode: LivingPanelMode,
    preset: Exclude<LivingPanelArchetypeId, 'gflow_ai_living'> = activePreset,
    intensity: number = activeIntensity,
    atmosphere: AtmosphereVfxKind = activeAtmosphere,
  ) => {
    setSaving(true);
    try {
      const res = await studioApi.setLivingPanel(project.id, {
        page: currentPage || 1,
        panel_id: panel.id,
        mode,
        preset,
        atmosphere: preset === 'atmosphere_depth' ? atmosphere : undefined,
        intensity,
        loop: true,
      });
      const updated = res.panels?.[panel.id] || {
        page: currentPage || 1,
        panel_id: panel.id,
        mode,
        preset,
        atmosphere: preset === 'atmosphere_depth' ? atmosphere : undefined,
        intensity,
        loop: true,
        bbox_norm: [0, 0, 1, 1] as [number, number, number, number],
      };
      setEntry(updated);
      const presetZh = LIVING_PANEL_PRESETS.find((p) => p.id === preset)?.label || preset;
      if (mode === 'living_fx') {
        onToast?.(
          `分格 ${panel.id} 已启用「${presetZh}」（真 2.5D 零抖动，阅读与导出即时生效）`,
          'success',
        );
      } else if (mode === 'static') {
        onToast?.(`分格 ${panel.id} 已恢复为静态原画`, 'info');
      }
    } catch (e) {
      onToast?.(`更新动态分格失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
    } finally {
      setSaving(false);
    }
  };

  const handlePrepareLayers = useCallback(
    async (force = false) => {
      setSplittingLayers(true);
      try {
        const res = await studioApi.getPanelLayers(project.id, panel.id, { force });
        setLayersInfo(res);
        if (force) {
          onToast?.(
            `分格 ${panel.id} 2.5D 前景/背景/流光三层分离完成（0 本地显存）！`,
            'success',
          );
        }
      } catch (e) {
        if (force) {
          onToast?.(`2.5D 分层准备失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
        }
      } finally {
        setSplittingLayers(false);
      }
    },
    [onToast, panel.id, project.id],
  );

  // Lazily fetch & hydrate full 2.5D split layers + Milestone 9 safety metrics (`frame_break_safe`, `parallax_safe`)
  useEffect(() => {
    if (activeMode !== 'living_fx') return;
    const panelKey = `${project.id}:${panel.id}`;
    if (fetchedLayersKeyRef.current === panelKey) return;

    let cancelled = false;
    fetchedLayersKeyRef.current = panelKey;
    setSplittingLayers(true);
    void studioApi
      .getPanelLayers(project.id, panel.id)
      .then((res) => {
        if (!cancelled) setLayersInfo(res);
      })
      .catch(() => {
        // silent fallback if panel image not yet rendered
      })
      .finally(() => {
        if (!cancelled) setSplittingLayers(false);
      });
    return () => {
      cancelled = true;
    };
  }, [activeMode, panel.id, project.id]);

  return (
    <>
      <div
        data-testid="living-panel-card"
        data-glow-card=""
        className="rounded-xl spatial-inspector-card border border-studio-border p-3 space-y-2.5"
      >
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5 min-w-0">
            <Sparkles className="w-3.5 h-3.5 studio-accent-text shrink-0" />
            <span className="text-xs font-semibold text-studio-text truncate">
              2.5D 动态分格
            </span>
          </div>
          <div className="flex items-center gap-1 shrink-0">
            {saving && <Loader2 className="w-3 h-3 animate-spin studio-accent-text" />}
            {activeMode !== 'static' ? (
              <span
                data-testid="living-panel-active-badge"
                className="px-1.5 py-0.5 rounded-full studio-badge-emerald text-[9.5px] font-semibold"
              >
                {activeMode === 'gflow_video' ? '☁️ AI活画格' : '✨ 2.5D高光'}
              </span>
            ) : isAutoHero ? (
              <span className="px-1.5 py-0.5 rounded-full studio-badge-indigo text-[9.5px] font-medium">
                推荐高光格
              </span>
            ) : (
              <span className="px-1.5 py-0.5 rounded-full studio-badge-neutral text-[9.5px] font-mono">
                {panel.id}
              </span>
            )}
          </div>
        </div>

        <p className="text-[10.5px] text-studio-muted leading-snug">
          黄金稀疏法则：建议每 1–2 页仅活化 1 格高光，用真 2.5D 景深与破格演出和 80% 静态原画形成惊艳反差！
        </p>

        {/* 3-Way Liquid Spring Mode Pill */}
        <LiquidTabs<LivingPanelMode>
          value={activeMode}
          onChange={(nextMode) => {
            if (nextMode === 'gflow_video') setGflowModalOpen(true);
            else if (nextMode === 'living_fx') {
              void commitLivingState('living_fx', activePreset, activeIntensity, activeAtmosphere);
            } else void commitLivingState('static');
          }}
          fullWidth
          className="bg-studio-panel"
          buttonClassName="h-7 px-1 text-[10.5px] font-semibold"
          options={[
            {
              id: 'static',
              testId: 'living-mode-static',
              disabled: saving,
              icon: <ImageIcon className="w-3 h-3 shrink-0" />,
              label: <span className="truncate">静态原画</span>,
              pillClassName: 'bg-studio-surface border border-studio-borderStrong shadow-sm',
            },
            {
              id: 'living_fx',
              testId: 'living-mode-living_fx',
              disabled: saving,
              icon: <Move3d className="w-3 h-3 shrink-0" />,
              label: <span className="truncate">2.5D 演出</span>,
              pillClassName: 'bg-indigo-600 shadow-sm shadow-indigo-500/30',
            },
            {
              id: 'gflow_video',
              testId: 'living-mode-gflow_video',
              disabled: saving,
              icon: <Cloud className="w-3 h-3 shrink-0" />,
              label: <span className="truncate">云端 AI 活画格</span>,
              pillClassName: 'bg-gradient-to-r from-sky-600 to-indigo-600 shadow-sm',
            },
          ]}
          activeTextClassName={activeMode === 'static' ? 'text-studio-text' : 'text-white'}
        />

        {/* 5 True Dynamic Manga 2.5D Archetypes + Optional Atmosphere Sub-Chips + Intensity */}
        {activeMode === 'living_fx' && (
          <div data-testid="living-fx-presets-grid" className="space-y-2 pt-0.5">
            <div className="grid grid-cols-1 gap-1.5">
              {LIVING_PANEL_PRESETS.map((p) => {
                const selected = activePreset === p.id;
                const frameBreakBlocked =
                  p.id === 'frame_break_pop' && layersInfo?.frame_break_safe === false;
                return (
                  <button
                    key={p.id}
                    type="button"
                    data-testid={`living-preset-${p.id}`}
                    disabled={saving}
                    onClick={() =>
                      void commitLivingState('living_fx', p.id, activeIntensity, activeAtmosphere)
                    }
                    title={
                      frameBreakBlocked
                        ? '此格主体顶部被格框裁切，导出与阅读时会自动降级为景深推镜防止断头穿帮'
                        : p.desc
                    }
                    className={`px-2.5 py-1.5 rounded-lg border text-left transition flex items-start gap-2 ${
                      selected
                        ? 'studio-badge-indigo'
                        : 'bg-studio-panel hover:bg-studio-hover border-studio-border text-studio-secondary hover:text-studio-text'
                    }`}
                  >
                    <span className="mt-0.5">{p.icon}</span>
                    <div className="min-w-0 flex-1">
                      <div className="text-[11px] font-semibold leading-tight flex items-center gap-1.5">
                        <span className="truncate">{p.label}</span>
                        {frameBreakBlocked && (
                          <span className="px-1 py-0.2 rounded studio-badge-amber text-[8.5px] font-semibold shrink-0">
                            防断头保护
                          </span>
                        )}
                      </div>
                      <div className="text-[9.5px] opacity-80 leading-snug truncate mt-0.5">
                        {p.desc}
                      </div>
                    </div>
                  </button>
                );
              })}
            </div>

            {/* Milestone 9: Anti-Guillotine Frame-Break & Subject-Split Parallax Safety Clarity Badges */}
            {(layersInfo?.frame_break_safe !== undefined && layersInfo?.frame_break_safe !== null) ||
            layersInfo?.parallax_safe === false ? (
              <div className="space-y-1">
                {layersInfo?.frame_break_safe === false ? (
                  <div
                    data-testid="living-frame-break-guard-badge"
                    className="rounded-lg studio-badge-amber px-2 py-1.5 text-[10px] leading-snug flex items-start gap-1.5"
                  >
                    <ShieldAlert className="w-3.5 h-3.5 shrink-0 mt-0.5" />
                    <span>
                      主体顶部贴边裁切
                      {typeof layersInfo.top_edge_crop_ratio === 'number'
                        ? ` (${Math.round(layersInfo.top_edge_crop_ratio * 100)}%)`
                        : ''}
                      ：「破格而出」会自动降级为景深推镜，避免断头穿帮
                    </span>
                  </div>
                ) : layersInfo?.frame_break_safe === true ? (
                  <div
                    data-testid="living-frame-break-guard-badge"
                    className="rounded-lg studio-badge-emerald px-2 py-1 text-[10px] leading-snug flex items-center gap-1.5 font-medium"
                  >
                    <CheckCircle2 className="w-3 h-3 shrink-0" />
                    <span>主体轮廓完整（顶部留白安全），适合「破格而出」高光演出</span>
                  </div>
                ) : null}

                {layersInfo?.parallax_safe === false && (
                  <div
                    data-testid="living-parallax-guard-badge"
                    className="rounded-lg studio-badge-amber px-2 py-1.5 text-[10px] leading-snug flex items-start gap-1.5"
                  >
                    <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5" />
                    <span>
                      前景主体分离度偏低（防发丝/五官错位）：已自动锁定静稳防撕裂，建议改用局部流光或静态原画
                    </span>
                  </div>
                )}
              </div>
            ) : null}

            {activePreset === 'atmosphere_depth' && (
              <div
                data-testid="living-atmosphere-flavors"
                className="flex items-center gap-1 flex-wrap pt-0.5"
              >
                <span className="text-[10px] text-studio-muted flex items-center gap-1 mr-0.5">
                  <Sun className="w-2.5 h-2.5" />
                  背后氛围
                </span>
                {ATMOSPHERE_FLAVORS.map((fl) => (
                  <button
                    key={fl.id}
                    type="button"
                    data-testid={`living-atm-${fl.id}`}
                    disabled={saving}
                    onClick={() =>
                      void commitLivingState('living_fx', 'atmosphere_depth', activeIntensity, fl.id)
                    }
                    className={`h-6 px-2 rounded-md border text-[10px] font-medium transition ${
                      activeAtmosphere === fl.id
                        ? 'studio-badge-indigo font-semibold'
                        : 'bg-studio-panel hover:bg-studio-hover border-studio-border text-studio-secondary'
                    }`}
                  >
                    {fl.label}
                  </button>
                ))}
              </div>
            )}

            <div className="flex items-center gap-2 text-[10.5px] pt-0.5">
              <span className="text-studio-muted shrink-0">景深幅度</span>
              <input
                type="range"
                data-testid="living-intensity-slider"
                min={0.2}
                max={1.0}
                step={0.1}
                value={activeIntensity}
                onChange={(e) =>
                  void commitLivingState(
                    'living_fx',
                    activePreset,
                    Number(e.target.value),
                    activeAtmosphere,
                  )
                }
                className="studio-range flex-1"
              />
              <span className="font-mono text-studio-text w-8 text-right">
                {Math.round(activeIntensity * 100)}%
              </span>
            </div>

            {/* 0-VRAM 2.5D Isometric 3-Plane X-Ray Preview (BG / FG / GLOW) */}
            <div className="pt-1 border-t border-studio-border/60">
              <LayerDepthMiniPreview
                bgUrl={layersInfo?.bg_url ?? entry?.bg_url ?? null}
                fgUrl={layersInfo?.fg_url ?? entry?.fg_url ?? null}
                glowMaskUrl={layersInfo?.glow_mask_url ?? entry?.glow_mask_url ?? null}
                panelUrl={
                  layersInfo?.panel_url ??
                  layersInfo?.panel_image_url ??
                  panel.image_url ??
                  entry?.panel_image_url ??
                  null
                }
                method={layersInfo?.method ?? null}
                fgCoverage={layersInfo?.fg_coverage ?? null}
                loading={splittingLayers}
                onRegenerate={() => void handlePrepareLayers(true)}
              />
            </div>
          </div>
        )}

        {activeMode === 'gflow_video' && (
          <div className="rounded-lg studio-badge-emerald px-2.5 py-1.5 text-[10.5px] flex items-center justify-between gap-2">
            <span className="truncate font-semibold">☁️ 云端 AI 活画格已绑定此格（锁机防抖）</span>
            <button
              type="button"
              onClick={() => setGflowModalOpen(true)}
              className="underline font-semibold shrink-0"
            >
              管理/预览
            </button>
          </div>
        )}
      </div>

      {/* Safe 2-Step Single-Shot gflow Upgrade Modal for this Panel */}
      {gflowModalOpen && (
        <div
          data-testid="inspector-gflow-modal"
          className="fixed inset-0 z-[70] bg-black/75 backdrop-blur-sm flex items-center justify-center p-4"
          onClick={() => setGflowModalOpen(false)}
        >
          <div
            className="w-full max-w-3xl rounded-2xl bg-studio-panel border border-studio-borderStrong shadow-float overflow-hidden"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="h-12 px-4 border-b border-studio-border flex items-center justify-between">
              <div className="text-xs font-bold text-studio-text flex items-center gap-2">
                <Cloud className="w-4 h-4 studio-accent-text" />
                <span>
                  将分格 {panel.id} (第 {currentPage} 页) 升级为云端 AI 活画格 (gflow · 锁机防抖 · 0显存)
                </span>
              </div>
              <button
                type="button"
                data-testid="inspector-gflow-modal-close"
                onClick={() => setGflowModalOpen(false)}
                className="w-7 h-7 rounded-lg hover:bg-studio-surface flex items-center justify-center text-studio-muted hover:text-studio-text"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <div className="p-4">
              <GflowBeatUpgradePanel
                project={project}
                initialPage={currentPage || 1}
                initialPanelId={panel.id}
                onClipsChanged={() => void loadEntry()}
                onToast={(m, k) => onToast?.(m, k)}
              />
            </div>
          </div>
        </div>
      )}
    </>
  );
};
