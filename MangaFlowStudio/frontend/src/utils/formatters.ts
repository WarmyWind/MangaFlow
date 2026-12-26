import type { JobState, PageScene, ProviderId, StylePreset } from '../types/studio';

export function isActiveGeneration(job: JobState | null): boolean {
  return !!job && ['initializing', 'queued', 'parsing', 'planning', 'running', 'cancelling'].includes(job.status);
}

type PageOrigin = Pick<PageScene, 'source_page_number' | 'source_page_numbers'>;

export function pageMapping(page: number, origin?: PageOrigin) {
  const numbers = origin?.source_page_numbers?.length
    ? origin.source_page_numbers
    : origin?.source_page_number ? [origin.source_page_number] : [];
  if (!numbers.length || (numbers.length === 1 && numbers[0] === page)) return null;
  const consecutive = numbers.every((n, i) => n === numbers[0] + i);
  const source = numbers.length === 1 ? `原书 P${numbers[0]}`
    : '原源 ' + (consecutive ? `#${numbers[0]}–#${numbers[numbers.length - 1]}` : numbers.map((n) => '#' + n).join('、'));
  return { source, label: `${source} → 工程 P${page}` };
}

export const MOSS_IMAGE_DEFAULTS = {
  model: 'moss_image_sft_int8_convrot.safetensors',
  clip_name: 'qwen3.5_9b_int8_convrot.safetensors',
  vae_name: 'flux2-vae.safetensors',
  steps: 36,
  cfg: 3.0,
  sampler_name: 'euler',
  scheduler: 'simple',
  flow_shift: 5.0,
} as const;

export const ANIMA_DEFAULTS = {
  model: 'oneObsessionBranch_matureAnimaV1.safetensors',
  clip_name: 'qwen_3_06b_base.safetensors',
  vae_name: 'qwen_image_vae.safetensors',
  steps: 28,
  cfg: 4.5,
  sampler_name: 'er_sde',
  scheduler: 'simple',
  flow_shift: null,
} as const;

export function normalizeProviderId(
  raw?: string | null,
  hints?: { api_key?: string | null; base_url?: string | null; api_type?: string | null; model?: string | null },
): ProviderId {
  const s = String(raw || '').trim().toLowerCase();
  if (s === 'external_api' || s === 'nano_banana' || s === 'openai' || s === 'openai_compat') {
    return 'external_api';
  }
  if (
    s === 'agy_image_generator' ||
    s === 'image_generator' ||
    s === 'external_hook' ||
    s === 'agy' ||
    s === 'antigravity'
  ) {
    if (
      (hints?.api_key && hints.api_key.trim()) ||
      (hints?.base_url && hints.base_url.trim()) ||
      (hints?.model && /^(gemini-|gpt-|dall-e|flux-pro)/i.test(hints.model.trim()))
    ) {
      return 'external_api';
    }
    return 'comfyui';
  }
  return 'comfyui';
}

export function formatProviderLabel(raw?: string | null): string {
  const norm = normalizeProviderId(raw);
  if (norm === 'external_api') return '外部生图 API';
  return 'ComfyUI';
}

const STYLE_TITLE_OVERRIDES: Record<string, string> = {
  noir_graphic_novel: '硬汉黑白红 · 暗黑侦探漫',
  limited_color_noir: '硬汉黑白红 · 暗黑侦探漫',
  seinen_gritty_realistic: '硬派写实青年漫',
  franco_belgian_ligne_claire: '欧漫清晰线彩绘',
  color_to_screentone: '彩绘转超级网点黑白',
};

export function cleanStyleTitle(style: StylePreset): string {
  if (STYLE_TITLE_OVERRIDES[style.id]) return STYLE_TITLE_OVERRIDES[style.id];
  return style.name
    .replace(/\s*\([^)]*\)\s*/g, '')
    .replace(/\b[sS]\d+\b/g, '')
    .replace(/\s+/g, ' ')
    .trim();
}

export function styleVisualMeta(style: StylePreset): {
  label: string;
  badgeClass: string;
  swatches: string[];
} {
  switch (style.color_mode) {
    case 'monochrome':
      return {
        label: '黑白网点',
        badgeClass: 'studio-badge-neutral',
        swatches: ['#0f172a', '#64748b', '#cbd5e1', '#ffffff'],
      };
    case 'color_to_screentone':
      return {
        label: '彩转网点',
        badgeClass: 'studio-badge-neutral',
        swatches: ['#1e293b', '#475569', '#94a3b8', '#f8fafc'],
      };
    case 'full_color':
      return {
        label: '全彩精绘',
        badgeClass: 'studio-badge-indigo',
        swatches: ['#4f46e5', '#06b6d4', '#f59e0b', '#ec4899'],
      };
    case 'watercolor':
      return {
        label: '水彩淡彩',
        badgeClass: 'studio-badge-pink',
        swatches: ['#f472b6', '#93c5fd', '#fde68a', '#fef2f2'],
      };
    case 'duotone':
      return {
        label: '双色专印',
        badgeClass: 'studio-badge-rose',
        swatches: ['#09090b', '#dc2626', '#71717a', '#fafafa'],
      };
    case 'ink_wash':
      return {
        label: '古风水墨',
        badgeClass: 'studio-badge-cyan',
        swatches: ['#1c1917', '#57534e', '#0d9488', '#e7e5e4'],
      };
    default:
      return {
        label: style.color_mode || '自定义',
        badgeClass: 'studio-badge-neutral',
        swatches: ['#4f46e5', '#64748b', '#cbd5e1', '#f8fafc'],
      };
  }
}

export function shortComfyPresetLabel(presetId: string, rawLabel: string): string {
  const id = presetId.toLowerCase();
  if (id.includes('moss')) return 'MOSS-Image';
  if (id.includes('turbo')) return 'Anima Turbo';
  if (id.includes('sdxl')) return 'SDXL';
  if (id.includes('line') || id.includes('sketch') || id.includes('hatch') || rawLabel.includes('排线')) return 'Anima 排线';
  if (id.includes('anima')) return 'Anima 1.0';
  return rawLabel.split('·')[0].split('(')[0].trim().slice(0, 14) || rawLabel;
}
