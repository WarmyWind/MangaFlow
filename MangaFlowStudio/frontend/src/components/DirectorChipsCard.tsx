import React, { useEffect, useState } from 'react';
import { Clapperboard, Loader2, Sparkles, Wand2 } from 'lucide-react';
import { LiquidTabs } from './LiquidTabs';
import type { DirectorChipAxis, DirectorChipsCatalog } from '../types/studio';

const FALLBACK_DIRECTOR_AXES: DirectorChipAxis[] = [
  {
    id: 'framing',
    label: '景别',
    chips: [
      { id: 'framing_wide', label: '大远景', axis: 'framing', role_hint: 'establishing', natural: 'wide establishing shot', danbooru: 'wide shot, scenery' },
      { id: 'framing_full', label: '全身动态', axis: 'framing', role_hint: 'action', natural: 'dynamic full body shot', danbooru: 'full body, dynamic pose' },
      { id: 'framing_medium', label: '中景对话', axis: 'framing', role_hint: 'medium', natural: 'medium shot waist-up', danbooru: 'upper body, cowboy shot' },
      { id: 'framing_closeup', label: '情绪特写', axis: 'framing', role_hint: 'closeup', natural: 'emotional close-up portrait', danbooru: 'close-up, portrait' },
      { id: 'framing_detail', label: '手部/道具细节', axis: 'framing', role_hint: 'insert', natural: 'macro insert shot focusing on hands and prop', danbooru: 'focus on hands, detail shot' },
    ],
  },
  {
    id: 'angle',
    label: '机位',
    chips: [
      { id: 'angle_eye', label: '平视自然', axis: 'angle', natural: 'eye-level natural camera angle', danbooru: 'straight-on' },
      { id: 'angle_low', label: '低角度仰拍', axis: 'angle', natural: 'dramatic low angle looking up', danbooru: 'from below, low angle' },
      { id: 'angle_high', label: '高角度俯视', axis: 'angle', natural: 'high angle looking down', danbooru: 'from above, high angle' },
      { id: 'angle_dutch', label: '荷兰角紧张', axis: 'angle', natural: 'tilted dutch angle creating tension', danbooru: 'dutch angle' },
      { id: 'angle_ots', label: '过肩镜头', axis: 'angle', natural: 'over-the-shoulder cinematic framing', danbooru: 'over-the-shoulder' },
    ],
  },
  {
    id: 'lighting',
    label: '光影',
    chips: [
      { id: 'light_campus', label: '校园柔光', axis: 'lighting', natural: 'soft bright daylight', danbooru: 'soft lighting, daylight' },
      { id: 'light_sunset', label: '日落逆光金边', axis: 'lighting', natural: 'warm sunset golden rim backlighting', danbooru: 'sunset, backlighting, golden hour' },
      { id: 'light_rain_neon', label: '雨夜霓虹反射', axis: 'lighting', natural: 'rainy night neon reflections', danbooru: 'night, rain, neon lights' },
      { id: 'light_silhouette', label: '高对比剪影', axis: 'lighting', natural: 'high-contrast dramatic chiaroscuro', danbooru: 'dramatic lighting, silhouette' },
      { id: 'light_memory', label: '温暖回忆柔焦', axis: 'lighting', natural: 'warm nostalgic soft bloom lighting', danbooru: 'warm lighting, lens flare, nostalgic' },
    ],
  },
  {
    id: 'emotion',
    label: '情绪',
    chips: [
      { id: 'emo_smile', label: '温柔微笑', axis: 'emotion', natural: 'gentle warm smile', danbooru: 'gentle smile' },
      { id: 'emo_shock', label: '震惊瞳孔收缩', axis: 'emotion', natural: 'shocked wide eyes with narrowed pupils', danbooru: 'shocked, wide-eyed' },
      { id: 'emo_tears', label: '含泪隐忍', axis: 'emotion', natural: 'tears welling in eyes holding back emotion', danbooru: 'tears, emotional' },
      { id: 'emo_determined', label: '坚定凝视', axis: 'emotion', natural: 'determined resolute gaze', danbooru: 'determined expression, serious' },
      { id: 'emo_blush', label: '羞涩脸红', axis: 'emotion', natural: 'shy gentle blush looking slightly away', danbooru: 'blush, shy' },
    ],
  },
];

interface DirectorChipsCardProps {
  panelId: string;
  catalog: DirectorChipsCatalog | null;
  initialChips?: string[];
  busy: boolean;
  compact?: boolean;
  onApplyChips: (panelId: string, chips: string[], alsoRegenerate: boolean) => Promise<void> | void;
}

export const DirectorChipsCard: React.FC<DirectorChipsCardProps> = ({
  panelId,
  catalog,
  initialChips = [],
  busy,
  compact = false,
  onApplyChips,
}) => {
  const axes = catalog?.axes?.length ? catalog.axes : FALLBACK_DIRECTOR_AXES;
  const [selected, setSelected] = useState<string[]>(initialChips);
  const [activeAxis, setActiveAxis] = useState<string>(axes[0]?.id || 'framing');

  useEffect(() => {
    setSelected(initialChips || []);
  }, [panelId, initialChips]);

  const toggleChip = (axisId: string, chipId: string) => {
    setSelected((prev) => {
      if (prev.includes(chipId)) {
        return prev.filter((id) => id !== chipId);
      }
      // Single-select per visual axis (e.g. one Framing + one Angle + one Lighting + one Emotion) for clean prompt synthesis
      const axisObj = axes.find((a) => a.id === axisId);
      const axisIds = new Set((axisObj?.chips || []).map((c) => c.id));
      return [...prev.filter((id) => !axisIds.has(id)), chipId];
    });
  };

  const selectedLabels = selected
    .map((id) => {
      for (const a of axes) {
        const hit = a.chips.find((c) => c.id === id);
        if (hit) return hit.label;
      }
      return id;
    })
    .filter(Boolean);

  const curAxis = axes.find((a) => a.id === activeAxis) || axes[0];

  return (
    <div
      data-testid="director-chips-card"
      data-glow-card=""
      className="rounded-xl spatial-inspector-card border border-studio-border p-3 space-y-2.5"
    >
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 min-w-0">
          <Clapperboard className="w-3.5 h-3.5 studio-accent-text shrink-0" />
          <span className="text-[11.5px] font-semibold text-studio-text truncate">
            镜头与情绪导演 ({panelId})
          </span>
        </div>
        {selected.length > 0 && (
          <button
            type="button"
            onClick={() => setSelected([])}
            className="text-[10px] text-studio-muted hover:text-studio-text shrink-0"
          >
            清空 ({selected.length})
          </button>
        )}
      </div>

      {/* 4 Axis Tabs — Liquid Spring Pill */}
      <LiquidTabs<string>
        value={activeAxis}
        onChange={setActiveAxis}
        fullWidth
        className="bg-studio-panel/80"
        buttonClassName="h-6 text-[10.5px] font-medium"
        options={axes.map((ax) => {
          const hasSelectionInAxis = ax.chips.some((c) => selected.includes(c.id));
          const isTab = activeAxis === ax.id;
          return {
            id: ax.id,
            testId: `director-axis-${ax.id}`,
            label: (
              <span className="inline-flex items-center gap-1">
                <span>{ax.label}</span>
                {hasSelectionInAxis && (
                  <span className={`w-1.5 h-1.5 rounded-full ${isTab ? 'bg-emerald-300' : 'bg-indigo-500'}`} />
                )}
              </span>
            ),
          };
        })}
      />

      {/* Visual Tactile Chips for Active Axis */}
      {curAxis && (
        <div className="flex flex-wrap gap-1.5">
          {curAxis.chips.map((chip) => {
            const isSel = selected.includes(chip.id);
            return (
              <button
                key={chip.id}
                type="button"
                data-testid={`director-chip-${chip.id}`}
                onClick={() => toggleChip(curAxis.id, chip.id)}
                title={`${chip.label} → ${chip.natural}`}
                className={`h-7 px-2 rounded-lg border text-[11px] font-medium transition ${
                  isSel
                    ? 'bg-indigo-600 border-indigo-500 text-white shadow-sm'
                    : 'bg-studio-panel hover:bg-studio-hover border-studio-border text-studio-text'
                }`}
              >
                {chip.label}
              </button>
            );
          })}
        </div>
      )}

      {/* Active Compiled Summary Preview */}
      {selectedLabels.length > 0 && (
        <div
          data-testid="director-chips-summary"
          className="rounded-lg bg-studio-panel/80 border border-studio-border px-2.5 py-1.5 text-[10.5px] text-studio-secondary flex items-center gap-1.5 flex-wrap"
        >
          <span className="font-semibold studio-accent-text shrink-0">已选镜头:</span>
          <span>{selectedLabels.join(' · ')}</span>
        </div>
      )}

      {/* Actions */}
      <div className={`grid gap-1.5 ${compact ? 'grid-cols-1' : 'grid-cols-2'}`}>
        <button
          type="button"
          data-testid="director-chips-apply-btn"
          disabled={busy || selected.length === 0}
          onClick={() => void onApplyChips(panelId, selected, false)}
          className="h-7.5 py-1 px-2.5 rounded-lg studio-soft-indigo-btn text-[11px] font-semibold flex items-center justify-center gap-1 disabled:opacity-45 transition"
        >
          {busy ? <Loader2 className="w-3 h-3 animate-spin" /> : <Wand2 className="w-3 h-3" />}
          <span>写入双语提示词</span>
        </button>
        {!compact && (
          <button
            type="button"
            data-testid="director-chips-apply-regen-btn"
            disabled={busy || selected.length === 0}
            onClick={() => void onApplyChips(panelId, selected, true)}
            className="h-7.5 py-1 px-2.5 rounded-lg bg-gradient-to-r from-indigo-600 to-violet-600 hover:from-indigo-500 hover:to-violet-500 text-white text-[11px] font-semibold flex items-center justify-center gap-1 shadow-sm disabled:opacity-45 transition"
          >
            {busy ? <Loader2 className="w-3 h-3 animate-spin" /> : <Sparkles className="w-3 h-3" />}
            <span>应用并重绘</span>
          </button>
        )}
      </div>
    </div>
  );
};
