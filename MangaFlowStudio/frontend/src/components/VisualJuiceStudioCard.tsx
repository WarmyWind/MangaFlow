import React, { useState } from 'react';
import {
  Flame,
  Loader2,
  Sparkles,
  Sticker,
  Trash2,
  Wand2,
  Zap,
} from 'lucide-react';
import type {
  PanelFxLayer,
  PanelFxType,
  SceneBubble,
  ScenePanel,
  SceneSticker,
  SfxPresetsCatalog,
  SfxStylePreset,
  StickerKind,
} from '../types/studio';

export const FALLBACK_SFX_STYLES: SfxStylePreset[] = [
  {
    id: 'impact_red',
    label: '火焰爆裂',
    fill: '#ef4444',
    outline: '#ffffff',
    outer_halo: '#111111',
    shadow_color: '#7f1d1d',
    shadow_dx: 5,
    shadow_dy: 6,
    scale_y: 1.15,
    skew_deg: -10,
    preview_text: '轰隆!!',
  },
  {
    id: 'gold_shock',
    label: '雷霆黄黑',
    fill: '#facc15',
    outline: '#111111',
    outer_halo: '#ffffff',
    shadow_color: '#111111',
    shadow_dx: 5,
    shadow_dy: 5,
    scale_y: 1.12,
    skew_deg: -8,
    preview_text: '咔嚓!',
  },
  {
    id: 'ice_tremble',
    label: '幽蓝颤抖',
    fill: '#38bdf8',
    outline: '#0f172a',
    outer_halo: '#e0f2fe',
    shadow_color: '#0369a1',
    shadow_dx: 4,
    shadow_dy: 4,
    scale_y: 1.05,
    skew_deg: -4,
    preview_text: '哗啦…',
  },
  {
    id: 'ink_brush',
    label: '豪放墨韵',
    fill: '#111111',
    outline: '#ffffff',
    outer_halo: '#111111',
    shadow_color: '#334155',
    shadow_dx: 4,
    shadow_dy: 5,
    scale_y: 1.18,
    skew_deg: -6,
    preview_text: '咚!!',
  },
  {
    id: 'neon_pop',
    label: '赛博霓虹',
    fill: '#e879f9',
    outline: '#3b0764',
    outer_halo: '#22d3ee',
    shadow_color: '#06b6d4',
    shadow_dx: 5,
    shadow_dy: 4,
    scale_y: 1.08,
    skew_deg: -7,
    preview_text: '嗡——',
  },
  {
    id: 'soft_heart',
    label: '少女粉晕',
    fill: '#f472b6',
    outline: '#ffffff',
    outer_halo: '#db2777',
    shadow_color: '#fbcfe8',
    shadow_dx: 3,
    shadow_dy: 4,
    scale_y: 1.02,
    skew_deg: 0,
    preview_text: '噗通♡',
  },
];

const FALLBACK_QUICK_BANK = [
  { text: '轰隆!!', sfx_style: 'impact_red', label: '爆炸' },
  { text: '咔嚓!', sfx_style: 'gold_shock', label: '断裂' },
  { text: '咚!', sfx_style: 'ink_brush', label: '震撼' },
  { text: '唰——', sfx_style: 'ice_tremble', label: '疾风' },
  { text: '噗通', sfx_style: 'soft_heart', label: '心动' },
  { text: '哗啦', sfx_style: 'ice_tremble', label: '雨声' },
  { text: 'ゴゴゴ', sfx_style: 'ink_brush', label: '压迫' },
  { text: 'BAM!', sfx_style: 'impact_red', label: '重击' },
];

const FALLBACK_FX_PRESETS: {
  type: PanelFxType;
  label: string;
  desc: string;
  default_layer: PanelFxLayer;
}[] = [
  {
    type: 'focus_lines',
    label: '径向集中线',
    desc: '聚焦情绪爆发中心',
    default_layer: { type: 'focus_lines', intensity: 0.72, density: 0.65, color: '#111111', center_x: 0.5, center_y: 0.5, angle: 0 },
  },
  {
    type: 'speed_lines',
    label: '速度冲刺线',
    desc: '奔跑与动作高速感',
    default_layer: { type: 'speed_lines', intensity: 0.7, density: 0.6, color: '#111111', center_x: 0.5, center_y: 0.5, angle: -18 },
  },
  {
    type: 'screentone_vignette',
    label: '网点暗角',
    desc: '经典日漫半调阴影氛围',
    default_layer: { type: 'screentone_vignette', intensity: 0.55, density: 0.6, color: '#111111', center_x: 0.5, center_y: 0.5, angle: 0 },
  },
  {
    type: 'flash_burst',
    label: '闪光高光',
    desc: '白光冲击/顿悟特效',
    default_layer: { type: 'flash_burst', intensity: 0.75, density: 0.6, color: '#ffffff', center_x: 0.5, center_y: 0.5, angle: 0 },
  },
];

const FALLBACK_STICKERS: { kind: StickerKind; label: string; default_color: string; default_size: number }[] = [
  { kind: 'anger_vein', label: '怒筋', default_color: '#ef4444', default_size: 62 },
  { kind: 'sweat_drop', label: '汗滴', default_color: '#38bdf8', default_size: 60 },
  { kind: 'sparkle', label: '闪光星', default_color: '#facc15', default_size: 64 },
  { kind: 'shock_bolt', label: '震惊电弧', default_color: '#f59e0b', default_size: 68 },
  { kind: 'heart_pop', label: '心动', default_color: '#f43f5e', default_size: 60 },
  { kind: 'gloom_lines', label: '阴沉黑线', default_color: '#334155', default_size: 72 },
];

export function renderStickerSvg(kind: string, color: string): React.ReactNode {
  switch (kind) {
    case 'anger_vein':
      return (
        <svg viewBox="0 0 36 36" className="w-5 h-5">
          <path
            d="M11 6 Q15 15 6 11 M25 6 Q21 15 30 11 M11 30 Q15 21 6 25 M25 30 Q21 21 30 25"
            fill="none"
            stroke={color || '#ef4444'}
            strokeWidth="3.2"
            strokeLinecap="round"
          />
        </svg>
      );
    case 'sweat_drop':
      return (
        <svg viewBox="0 0 36 36" className="w-5 h-5">
          <path
            d="M18 4 C24 13 28 19 28 24 A10 10 0 1 1 8 24 C8 19 12 13 18 4 Z"
            fill={color || '#38bdf8'}
            stroke="#111111"
            strokeWidth="2.2"
          />
          <circle cx="15" cy="22" r="2.2" fill="#ffffff" />
        </svg>
      );
    case 'sparkle':
      return (
        <svg viewBox="0 0 36 36" className="w-5 h-5">
          <path
            d="M18 3 L21.5 14.5 L33 18 L21.5 21.5 L18 33 L14.5 21.5 L3 18 L14.5 14.5 Z"
            fill={color || '#facc15'}
            stroke="#111111"
            strokeWidth="1.8"
          />
        </svg>
      );
    case 'shock_bolt':
      return (
        <svg viewBox="0 0 36 36" className="w-5 h-5">
          <path
            d="M21 3 L8 20 H17 L14 33 L28 15 H19 Z"
            fill={color || '#f59e0b'}
            stroke="#111111"
            strokeWidth="1.8"
            strokeLinejoin="round"
          />
        </svg>
      );
    case 'heart_pop':
      return (
        <svg viewBox="0 0 36 36" className="w-5 h-5">
          <path
            d="M18 31 C10 24 5 19 5 13 A6.5 6.5 0 0 1 18 10 A6.5 6.5 0 0 1 31 13 C31 19 26 24 18 31 Z"
            fill={color || '#f43f5e'}
            stroke="#111111"
            strokeWidth="1.8"
          />
        </svg>
      );
    default:
      return (
        <svg viewBox="0 0 36 36" className="w-5 h-5">
          <path
            d="M7 5 V31 M13 4 V29 M19 6 V32 M25 4 V28 M30 7 V30"
            stroke={color || '#334155'}
            strokeWidth="2.4"
            strokeLinecap="round"
          />
        </svg>
      );
  }
}

interface VisualJuiceStudioCardProps {
  catalog: SfxPresetsCatalog | null;
  activePanel: ScenePanel | null;
  selectedBubble: SceneBubble | null;
  stickers: SceneSticker[];
  busy: boolean;
  onInsertStyledSfx: (text: string, sfxStyle: string) => void;
  onApplySfxStyle: (bubbleId: string, sfxStyle: string) => void;
  onSetPanelFx: (panelId: string, layers: PanelFxLayer[]) => void;
  onAddSticker: (kind: string, color?: string, size?: number) => void;
  onDeleteSticker: (stickerId: string) => void;
}

export const VisualJuiceStudioCard: React.FC<VisualJuiceStudioCardProps> = ({
  catalog,
  activePanel,
  selectedBubble,
  stickers,
  busy,
  onInsertStyledSfx,
  onApplySfxStyle,
  onSetPanelFx,
  onAddSticker,
  onDeleteSticker,
}) => {
  const sfxStyles = catalog?.sfx_styles?.length ? catalog.sfx_styles : FALLBACK_SFX_STYLES;
  const quickBank = catalog?.sfx_quick_bank?.length ? catalog.sfx_quick_bank : FALLBACK_QUICK_BANK;
  const fxPresets = catalog?.panel_fx_presets?.length ? catalog.panel_fx_presets : FALLBACK_FX_PRESETS;
  const stickerPresets = catalog?.sticker_presets?.length ? catalog.sticker_presets : FALLBACK_STICKERS;

  const currentFxLayers = activePanel?.fx_layers || [];
  const primaryFx = currentFxLayers[0] || null;
  const [intensityDraft, setIntensityDraft] = useState<number>(primaryFx?.intensity ?? 0.72);

  const isSelectedSfx =
    selectedBubble && (selectedBubble.kind === 'sfx' || selectedBubble.kind === 'title');

  const togglePanelFx = (presetType: string, defaultLayer: PanelFxLayer) => {
    if (!activePanel) return;
    const exists = currentFxLayers.some((l) => l.type === presetType);
    const next = exists
      ? currentFxLayers.filter((l) => l.type !== presetType)
      : [...currentFxLayers, { ...defaultLayer, intensity: intensityDraft }];
    onSetPanelFx(activePanel.id, next);
  };

  return (
    <div
      data-testid="visual-juice-studio-card"
      className="rounded-xl bg-studio-surface/90 border border-studio-border p-3 space-y-3"
    >
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-1.5">
          <Wand2 className="w-3.5 h-3.5 studio-accent-text" />
          <span className="text-[11.5px] font-semibold text-studio-text">
            特效与艺术拟声词 (FX &amp; SFX)
          </span>
        </div>
        {busy && <Loader2 className="w-3.5 h-3.5 animate-spin studio-accent-text" />}
      </div>

      {/* 1. Expressive SFX Art Typography Swatches */}
      <div className="space-y-1.5">
        <div className="text-[10.5px] font-medium text-studio-secondary flex items-center justify-between">
          <span className="flex items-center gap-1">
            <Flame className="w-3 h-3 studio-rose-text" />
            <span>艺术拟声词预设（{isSelectedSfx ? '点选换肤' : '点选即插入'}）</span>
          </span>
        </div>
        <div className="grid grid-cols-3 gap-1.5">
          {sfxStyles.map((st) => {
            const active = isSelectedSfx && selectedBubble?.sfx_style === st.id;
            return (
              <button
                key={st.id}
                type="button"
                data-testid={`sfx-preset-${st.id}`}
                onClick={() => {
                  if (isSelectedSfx && selectedBubble) {
                    onApplySfxStyle(selectedBubble.id, st.id);
                  } else {
                    onInsertStyledSfx(st.preview_text || '轰隆!!', st.id);
                  }
                }}
                className={`p-1.5 rounded-lg border flex flex-col items-center justify-center gap-0.5 transition ${
                  active
                    ? 'border-indigo-500 ring-1 ring-indigo-500/45 bg-studio-panel'
                    : 'border-studio-border bg-studio-panel/75 hover:border-studio-borderStrong'
                }`}
              >
                <span
                  className="text-xs font-black tracking-tight leading-none"
                  style={{
                    color: st.fill,
                    textShadow: `1px 1px 0 ${st.outline}, -1px -1px 0 ${st.outline}, 2px 2px 0 ${st.shadow_color}`,
                  }}
                >
                  {st.preview_text || '轰隆!'}
                </span>
                <span className="text-[9.5px] text-studio-muted truncate max-w-full">{st.label}</span>
              </button>
            );
          })}
        </div>

        {/* Quick-Insert Curated SFX Bank */}
        <div className="flex flex-wrap gap-1 pt-0.5">
          {quickBank.map((chip, idx) => (
            <button
              key={`${chip.text}-${idx}`}
              type="button"
              data-testid={`sfx-quick-chip-${idx}`}
              onClick={() => onInsertStyledSfx(chip.text, chip.sfx_style)}
              title={`一键插入「${chip.text}」(${chip.label})`}
              className="px-2 py-0.5 rounded-md bg-studio-panel hover:bg-studio-hover border border-studio-border text-[10.5px] font-bold text-studio-text transition"
            >
              {chip.text}
            </button>
          ))}
        </div>
      </div>

      {/* 2. Procedural Panel FX Overlays (Focus / Speed / Screentone / Flash) */}
      <div className="space-y-1.5 pt-2 border-t border-studio-border">
        <div className="flex items-center justify-between text-[10.5px]">
          <span className="font-medium text-studio-secondary flex items-center gap-1">
            <Zap className="w-3 h-3 studio-amber-text" />
            <span>
              画格漫感特效 {activePanel ? `(${activePanel.id})` : ''}
            </span>
          </span>
          {currentFxLayers.length > 0 && activePanel && (
            <button
              type="button"
              data-testid="panel-fx-clear-btn"
              disabled={busy}
              onClick={() => onSetPanelFx(activePanel.id, [])}
              className="text-[10px] studio-rose-text hover:underline"
            >
              清空特效
            </button>
          )}
        </div>

        <div className="grid grid-cols-2 gap-1.5">
          {fxPresets.map((fx) => {
            const active = currentFxLayers.some((l) => l.type === fx.type);
            return (
              <button
                key={fx.type}
                type="button"
                data-testid={`panel-fx-toggle-${fx.type}`}
                disabled={busy || !activePanel}
                onClick={() => togglePanelFx(fx.type, fx.default_layer)}
                className={`h-8 px-2 rounded-lg border text-[11px] font-medium flex items-center justify-between gap-1 transition disabled:opacity-45 ${
                  active
                    ? 'bg-indigo-600 border-indigo-500 text-white shadow-sm'
                    : 'bg-studio-panel hover:bg-studio-hover border-studio-border text-studio-text'
                }`}
              >
                <span className="truncate">{fx.label}</span>
                {active && <Sparkles className="w-3 h-3 shrink-0" />}
              </button>
            );
          })}
        </div>

        {currentFxLayers.length > 0 && activePanel && (
          <div className="flex items-center gap-2 pt-0.5 text-[10.5px]">
            <span className="text-studio-muted shrink-0">特效强度</span>
            <input
              type="range"
              data-testid="panel-fx-intensity-slider"
              min={0.2}
              max={1.0}
              step={0.05}
              value={intensityDraft}
              onChange={(e) => {
                const v = Number(e.target.value);
                setIntensityDraft(v);
              }}
              onMouseUp={() =>
                onSetPanelFx(
                  activePanel.id,
                  currentFxLayers.map((l) => ({ ...l, intensity: intensityDraft })),
                )
              }
              className="studio-range flex-1"
            />
            <span className="font-mono text-studio-text w-8 text-right">
              {Math.round(intensityDraft * 100)}%
            </span>
          </div>
        )}
      </div>

      {/* 3. Vector Emotion Sticker Stamps */}
      <div className="space-y-1.5 pt-2 border-t border-studio-border">
        <div className="text-[10.5px] font-medium text-studio-secondary flex items-center gap-1">
          <Sticker className="w-3 h-3 studio-emerald-text" />
          <span>一键情绪贴纸（画布可自由拖拽缩放）</span>
        </div>
        <div className="grid grid-cols-3 gap-1.5">
          {stickerPresets.map((st) => (
            <button
              key={st.kind}
              type="button"
              data-testid={`sticker-add-${st.kind}`}
              disabled={busy}
              onClick={() => onAddSticker(st.kind, st.default_color, st.default_size)}
              className="h-11 px-1.5 rounded-lg bg-studio-panel hover:bg-studio-hover border border-studio-border flex flex-col items-center justify-center gap-0.5 transition disabled:opacity-45"
            >
              {renderStickerSvg(st.kind, st.default_color)}
              <span className="text-[9.5px] font-medium text-studio-text">{st.label}</span>
            </button>
          ))}
        </div>

        {stickers.length > 0 && (
          <div className="flex flex-wrap gap-1 pt-1">
            {stickers.map((s) => {
              const preset = stickerPresets.find((p) => p.kind === s.kind);
              return (
                <span
                  key={s.id}
                  data-testid={`sticker-chip-${s.id}`}
                  className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-studio-panel border border-studio-border text-[10px] text-studio-text"
                >
                  <span>{preset?.label || s.kind}</span>
                  <button
                    type="button"
                    data-testid={`sticker-delete-${s.id}`}
                    onClick={() => onDeleteSticker(s.id)}
                    className="text-studio-muted hover:text-rose-500 transition"
                    title="移除该贴纸"
                  >
                    <Trash2 className="w-2.5 h-2.5" />
                  </button>
                </span>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
};
