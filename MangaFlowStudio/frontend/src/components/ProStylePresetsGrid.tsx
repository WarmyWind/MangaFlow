import React from 'react';
import { Check, Loader2, Sparkles } from 'lucide-react';
import type { ProStylePreset } from '../types/studio';

export const BUILTIN_PRO_STYLE_PRESETS: ProStylePreset[] = [
  {
    id: 'healing_watercolor_moss',
    name: '日漫治愈全彩手绘水彩',
    subtitle: 'MOSS Scheme A + BiRefNet 背景保护',
    tagline: '柔和透明水彩光影 · 人物无损防污染 · 治愈情感番首选',
    style_preset: 'watercolor_romance',
    badge: '旗舰推荐',
    accent_gradient: ['#6366f1', '#ec4899'],
    palette: ['#6366f1', '#f472b6', '#93c5fd', '#fef3c7'],
    lettering_fonts: { speech_font: 'chill_round', narration_font: 'lxgw_wenkai', sfx_font: 'smiley_sans' },
    pacing_budget: { chars_per_page_min: 300, chars_per_page_max: 450, target_chars_per_page: 360 },
    recommended_for: ['都市治愈', '青春恋爱', '温馨日常'],
    beginner_tips: ['自动开启人物防污染与背景柔和虚化', '自动匹配寒蝉半圆体与文楷旁白'],
  },
  {
    id: 'shonen_bw_screentone',
    name: '热血少年黑白网点漫',
    subtitle: '出版级纯黑墨线 + 65LPI 商业网点',
    tagline: '纯黑锐利墨线 + 商业网点质感 · 少年周刊连载风格',
    style_preset: 'monochrome_seinen',
    badge: '经典连载',
    accent_gradient: ['#1e293b', '#64748b'],
    palette: ['#0f172a', '#475569', '#cbd5e1', '#f8fafc'],
    lettering_fonts: { speech_font: 'chill_round', narration_font: 'lxgw_wenkai', sfx_font: 'smiley_sans' },
    pacing_budget: { chars_per_page_min: 320, chars_per_page_max: 450, target_chars_per_page: 380 },
    recommended_for: ['热血战斗', '悬疑推理', '青年硬派'],
    beginner_tips: ['自动强化墨线锐度与破框冲击张力', '高张力拟声字自动匹配得意黑'],
  },
  {
    id: 'cyber_scifi_cinematic',
    name: '赛博科幻霓虹漫',
    subtitle: '宽银幕霓虹氛围 + 清透全息质感',
    tagline: '冷暖霓虹光影 · 金属机械与全息高光 · 宽幅质感分镜',
    style_preset: 'full_color_anime',
    badge: '科幻质感',
    accent_gradient: ['#0ea5e9', '#8b5cf6'],
    palette: ['#0ea5e9', '#8b5cf6', '#ec4899', '#0f172a'],
    lettering_fonts: { speech_font: 'chill_round', narration_font: 'lxgw_wenkai', sfx_font: 'smiley_sans' },
    pacing_budget: { chars_per_page_min: 300, chars_per_page_max: 420, target_chars_per_page: 350 },
    recommended_for: ['未来科幻', '机甲废土', '悬疑都市'],
    beginner_tips: ['保留清透全息质感与宽银幕构图', '多人对话自动优化镜头景别'],
  },
  {
    id: 'guofeng_ink_wash',
    name: '国风清透水墨',
    subtitle: '留白宣纸质感 + 青绿淡彩笔韵',
    tagline: '东方水墨写意与留白构图 · 仙侠古风江湖雅韵',
    style_preset: 'guofeng_ink_wash',
    badge: '东方美学',
    accent_gradient: ['#0f766e', '#b45309'],
    palette: ['#0f766e', '#1c1917', '#d6d3d1', '#b45309'],
    lettering_fonts: { speech_font: 'lxgw_wenkai', narration_font: 'noto_serif_sc', sfx_font: 'smiley_sans' },
    pacing_budget: { chars_per_page_min: 280, chars_per_page_max: 400, target_chars_per_page: 340 },
    recommended_for: ['仙侠古风', '武侠江湖', '志怪奇谈'],
    beginner_tips: ['自动匹配文楷与出版级宋体字', '留足意境空镜与水墨呼吸感'],
  },
  {
    id: 'modern_webtoon_strip',
    name: '现代条漫全彩畅读',
    subtitle: '手机竖屏长图优化 · 鲜明上色节奏',
    tagline: '专为手机端条漫阅读优化的鲜明赛璐璐色彩与清爽分镜',
    style_preset: 'webtoon_full_color',
    badge: '条漫爆款',
    accent_gradient: ['#f59e0b', '#ef4444'],
    palette: ['#f59e0b', '#fb7185', '#38bdf8', '#fef9c3'],
    lettering_fonts: { speech_font: 'chill_round', narration_font: 'lxgw_wenkai', sfx_font: 'smiley_sans' },
    pacing_budget: { chars_per_page_min: 280, chars_per_page_max: 400, target_chars_per_page: 330 },
    export_recommendation: 'webtoon',
    recommended_for: ['都市爽文', '快节奏连载', '手机条漫'],
    beginner_tips: ['推荐导出「手机条漫长图 PNG」', '自动加大对白字号更易手机阅读'],
  },
];

const PRESET_ART_BY_ID: Record<string, string> = {
  healing_watercolor_moss: '/art/preset_anime_watercolor.webp',
  shonen_bw_screentone: '/art/preset_shonen_bw_ink.webp',
  cyber_scifi_cinematic: '/art/preset_cyber_cinema.webp',
  guofeng_ink_wash: '/art/preset_guofeng_ink.webp',
  modern_webtoon_strip: '/art/preset_webtoon_color.webp',
};

const PRESET_ART_BY_STYLE: Record<string, string> = {
  watercolor_romance: '/art/preset_anime_watercolor.webp',
  watercolor_shojo: '/art/preset_anime_watercolor.webp',
  monochrome_seinen: '/art/preset_shonen_bw_ink.webp',
  shonen_action_ink: '/art/preset_shonen_bw_ink.webp',
  full_color_anime: '/art/preset_cyber_cinema.webp',
  cyberpunk_duotone: '/art/preset_cyber_cinema.webp',
  guofeng_ink_wash: '/art/preset_guofeng_ink.webp',
  webtoon_full_color: '/art/preset_webtoon_color.webp',
  webtoon_color: '/art/preset_webtoon_color.webp',
};

const FONT_NAME_ZH: Record<string, string> = {
  chill_round: '寒蝉半圆体',
  lxgw_wenkai: '霞鹜文楷',
  smiley_sans: '得意黑',
  noto_serif_sc: '思源宋体',
  noto_sans_sc: '思源黑体',
  source_han_sans: '思源黑体',
  source_han_serif: '思源宋体',
};

function formatFontPair(lf?: ProStylePreset['lettering_fonts']): string {
  if (!lf) return '自动匹配商用字体';
  const sp = lf.speech_font ? FONT_NAME_ZH[lf.speech_font] || lf.speech_font : '';
  const nr = lf.narration_font ? FONT_NAME_ZH[lf.narration_font] || lf.narration_font : '';
  if (sp && nr && sp !== nr) return `${sp} + ${nr}`;
  return sp || nr || '自动匹配商用字体';
}

interface ProStylePresetsGridProps {
  presets?: ProStylePreset[];
  selectedPresetId?: string;
  selectedStyleId?: string;
  applyingId?: string | null;
  compact?: boolean;
  onSelectPreset: (preset: ProStylePreset) => void;
}

export const ProStylePresetsGrid: React.FC<ProStylePresetsGridProps> = ({
  presets,
  selectedPresetId,
  selectedStyleId,
  applyingId = null,
  compact = false,
  onSelectPreset,
}) => {
  const items = presets && presets.length > 0 ? presets : BUILTIN_PRO_STYLE_PRESETS;

  return (
    <div
      data-testid="pro-style-presets-grid"
      className={
        compact
          ? 'grid grid-cols-1 sm:grid-cols-2 gap-2.5'
          : 'grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-5 gap-3'
      }
    >
      {items.map((pr, itemIdx) => {
        const isSelected =
          (selectedPresetId && selectedPresetId === pr.id) ||
          (!selectedPresetId && selectedStyleId && selectedStyleId === pr.style_preset);
        const isApplying = applyingId === pr.id;
        const spanFullCompact = compact && items.length % 2 === 1 && itemIdx === items.length - 1;
        const grad = pr.accent_gradient && pr.accent_gradient.length >= 2
          ? pr.accent_gradient
          : pr.palette && pr.palette.length >= 2
            ? [pr.palette[0], pr.palette[1]]
            : ['#6366f1', '#8b5cf6'];
        const swatches = pr.palette && pr.palette.length >= 2 ? pr.palette : [grad[0], grad[1]];
        const pacingMin = pr.pacing_budget?.chars_per_page_min ?? 300;
        const pacingMax = pr.pacing_budget?.chars_per_page_max ?? 450;
        const artUrl = PRESET_ART_BY_ID[pr.id] || PRESET_ART_BY_STYLE[pr.style_preset] || '';

        return (
          <button
            key={pr.id}
            type="button"
            data-glow-card=""
            data-testid={`pro-preset-card-${pr.id}`}
            disabled={Boolean(applyingId)}
            onClick={() => onSelectPreset(pr)}
            className={`group relative rounded-xl border text-left overflow-hidden transition-all duration-200 hover:-translate-y-0.5 active:scale-[0.98] ${
              spanFullCompact ? 'sm:col-span-2 flex flex-col sm:flex-row' : 'flex flex-col'
            } ${
              isSelected
                ? 'border-indigo-500 ring-2 ring-indigo-500/35 bg-studio-surface shadow-md'
                : 'border-studio-border bg-studio-surface/70 hover:bg-studio-surface hover:border-studio-borderStrong'
            }`}
          >
            {/* Custom Illustrated Art Header Preview Strip */}
            <div
              className={`relative overflow-hidden px-3 py-2 flex items-start justify-between shrink-0 ${
                spanFullCompact ? 'h-20 sm:h-auto sm:w-48' : 'h-20 w-full'
              }`}
              style={{
                background: `linear-gradient(130deg, ${grad[0]} 0%, ${grad[1]} 100%)`,
              }}
            >
              {artUrl && (
                <img
                  src={artUrl}
                  alt={pr.name}
                  loading="lazy"
                  draggable={false}
                  className="absolute inset-0 w-full h-full object-cover transition-transform duration-500 ease-out group-hover:scale-105"
                />
              )}
              <div className="absolute inset-0 bg-gradient-to-t from-black/65 via-black/20 to-black/25" />
              <span className="relative z-10 px-2 py-0.5 rounded-full bg-black/45 backdrop-blur-sm text-[10px] font-semibold text-white border border-white/15">
                {pr.badge || '商业预设'}
              </span>
              <span className="relative z-10 flex items-center gap-1">
                {isApplying ? (
                  <span className="w-5 h-5 rounded-full bg-indigo-600 text-white flex items-center justify-center shadow">
                    <Loader2 className="w-3 h-3 animate-spin" />
                  </span>
                ) : isSelected ? (
                  <span className="w-5 h-5 rounded-full bg-emerald-500 text-white flex items-center justify-center shadow">
                    <Check className="w-3 h-3" />
                  </span>
                ) : (
                  <Sparkles className="w-3.5 h-3.5 text-white/85 opacity-0 group-hover:opacity-100 transition" />
                )}
              </span>
              <div className="absolute bottom-1.5 right-2.5 z-10 flex items-center gap-1">
                {swatches.slice(0, 4).map((hex, idx) => (
                  <span
                    key={idx}
                    className="w-2.5 h-2.5 rounded-full border border-white/60 shadow-sm"
                    style={{ backgroundColor: hex }}
                  />
                ))}
              </div>
            </div>

            {/* Card Content */}
            <div className="p-3 flex-1 flex flex-col gap-1.5">
              <div className="text-[12.5px] font-semibold text-studio-text leading-snug">
                {pr.name}
              </div>
              <p className="text-[11px] text-studio-secondary leading-relaxed line-clamp-2">
                {pr.tagline || pr.subtitle}
              </p>

              {!compact && pr.recommended_for && pr.recommended_for.length > 0 && (
                <div className="flex flex-wrap gap-1 pt-0.5">
                  {pr.recommended_for.slice(0, 3).map((tag) => (
                    <span
                      key={tag}
                      className="px-1.5 py-0.5 rounded bg-studio-panel border border-studio-border text-[9.5px] text-studio-muted"
                    >
                      {tag}
                    </span>
                  ))}
                </div>
              )}

              <div className="mt-auto pt-1.5 border-t border-studio-border/60 flex items-center justify-between gap-2 text-[10px] text-studio-muted">
                <span className="truncate">{formatFontPair(pr.lettering_fonts)}</span>
                <span className="font-mono shrink-0">{pacingMin}-{pacingMax}字/页</span>
              </div>
            </div>
          </button>
        );
      })}
    </div>
  );
};
