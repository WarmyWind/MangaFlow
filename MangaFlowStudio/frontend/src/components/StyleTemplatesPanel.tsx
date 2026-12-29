import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  ClipboardCopy,
  Cloud,
  Copy,
  Download,
  ExternalLink,
  FolderDown,
  Loader2,
  Palette,
  Plus,
  RefreshCw,
  Save,
  Search,
  ShieldCheck,
  Sparkles,
  Trash2,
} from 'lucide-react';
import {
  applyStyleTemplateToProject,
  cloneStyleTemplate,
  createStyleTemplate,
  deleteStyleTemplate,
  listStyleTemplates,
  saveStyleTemplateFromProject,
  unwrapStyleTemplate,
  updateStyleTemplate,
} from '../api/workbench';
import { ANIMA_DEFAULTS, MOSS_IMAGE_DEFAULTS } from '../utils/formatters';
import type {
  BackendCapabilities,
  ComfyArchitecture,
  ProjectDetail,
  StyleTemplate,
  StyleTemplateCategoryId,
  StyleTemplateCategoryInfo,
  StyleTemplateLoraItem,
} from '../types/studio';

export const STYLE_CATEGORY_LABELS: Record<string, string> = {
  all: '全部画风',
  jp_bw: '日漫黑白',
  full_color_webtoon: '全彩条漫',
  guofeng_watercolor: '国风/水彩',
  western_euro: '欧美/欧漫',
  scifi_dark: '科幻/暗黑',
  fantasy_cute: '奇幻/萌系',
  custom: '我的自定义',
};

export const STYLE_TEMPLATE_PREVIEW_ART: Record<string, string> = {
  healing_watercolor_moss: '/art/preset_anime_watercolor.webp',
  shonen_bw_screentone: '/art/preset_shonen_bw_ink.webp',
  seinen_detailed_monochrome: '/art/preset_shonen_bw_ink.webp',
  modern_webtoon_strip: '/art/preset_webtoon_color.webp',
  guofeng_ink_wash: '/art/preset_guofeng_ink.webp',
  dark_cyberpunk_neon: '/art/preset_cyber_cinema.webp',
  cyber_scifi_cinematic: '/art/preset_cyber_cinema.webp',
};

const FONT_OPTIONS = [
  { id: 'chill_round', label: '寒蝉半圆体（日漫常规对白）' },
  { id: 'lxgw_wenkai', label: '霞鹜文楷（旁白/古风/水彩）' },
  { id: 'smiley_sans', label: '得意黑（呐喊/拟声/美漫）' },
  { id: 'noto_serif_sc', label: '思源宋体（出版明朝/旁白）' },
  { id: 'noto_sans_sc', label: '思源黑体（硬派青年/科幻）' },
];

const COLOR_MODE_OPTIONS = [
  { id: 'full_color', label: '全彩精绘' },
  { id: 'monochrome', label: '纯黑白网点' },
  { id: 'watercolor', label: '手绘水彩' },
  { id: 'ink_wash', label: '古风水墨' },
  { id: 'duotone', label: '双色专印' },
];

interface StyleTemplatesPanelProps {
  open: boolean;
  initialTemplateId?: string | null;
  initialAction?: 'browse' | 'create' | 'save_from_project';
  activeProject: ProjectDetail | null;
  backends: BackendCapabilities | null;
  onTemplatesChanged?: (templates: StyleTemplate[]) => void;
  onApplied?: (projectId: string, tpl: StyleTemplate) => Promise<void> | void;
  onOpenLoraHub?: (ctx?: { architecture?: string; search?: string }) => void;
  onToast: (msg: string, kind?: 'info' | 'success' | 'error') => void;
}

interface StyleDraft {
  name: string;
  subtitle: string;
  tagline: string;
  category: StyleTemplateCategoryId;
  badge: string;
  base_style_preset: string;
  color_mode: string;
  reading_direction: 'rtl' | 'ltr';
  text_orientation: 'vertical' | 'horizontal';
  enable_pop_out: boolean;
  bg_focus_strength: number;
  bg_dedetail_enabled: boolean;
  is_anime_like: boolean;
  provider: 'comfyui' | 'external_api';
  architecture: ComfyArchitecture;
  model: string;
  clip_name: string;
  vae_name: string;
  steps: number;
  cfg: number;
  sampler_name: string;
  scheduler: string;
  flow_shift: number | null;
  loras: StyleTemplateLoraItem[];
  style_prompt_natural: string;
  style_tags_danbooru: string;
  style_negative_prompt: string;
  speech_font: string;
  narration_font: string;
  sfx_font: string;
  best_for_text: string;
  tags_text: string;
  palette: string[];
  accent_gradient: [string, string];
}

function templateToDraft(tpl: StyleTemplate): StyleDraft {
  return {
    name: tpl.name || '',
    subtitle: tpl.subtitle || '',
    tagline: tpl.tagline || '',
    category: tpl.category || 'custom',
    badge: tpl.badge || '自定义画风',
    base_style_preset: tpl.base_style_preset || 'full_color_anime',
    color_mode: tpl.color_mode || 'full_color',
    reading_direction: tpl.reading_direction === 'ltr' ? 'ltr' : 'rtl',
    text_orientation: tpl.text_orientation === 'horizontal' ? 'horizontal' : 'vertical',
    enable_pop_out: tpl.enable_pop_out ?? true,
    bg_focus_strength: tpl.bg_focus_strength ?? 0.6,
    bg_dedetail_enabled: Boolean(tpl.bg_dedetail_enabled),
    is_anime_like: tpl.is_anime_like !== false,
    provider: tpl.provider === 'external_api' ? 'external_api' : 'comfyui',
    architecture: (tpl.architecture || 'moss_image') as ComfyArchitecture,
    model: tpl.model || MOSS_IMAGE_DEFAULTS.model,
    clip_name: tpl.clip_name || MOSS_IMAGE_DEFAULTS.clip_name,
    vae_name: tpl.vae_name || MOSS_IMAGE_DEFAULTS.vae_name,
    steps: tpl.steps ?? 34,
    cfg: tpl.cfg ?? 3.2,
    sampler_name: tpl.sampler_name || 'euler',
    scheduler: tpl.scheduler || 'simple',
    flow_shift: tpl.flow_shift ?? (tpl.architecture === 'moss_image' ? 5.0 : null),
    loras: (tpl.loras || []).map((l) => ({ ...l })),
    style_prompt_natural: tpl.style_prompt_natural || '',
    style_tags_danbooru: tpl.style_tags_danbooru || '',
    style_negative_prompt: tpl.style_negative_prompt || '',
    speech_font: tpl.lettering_fonts?.speech_font || 'chill_round',
    narration_font: tpl.lettering_fonts?.narration_font || 'lxgw_wenkai',
    sfx_font: tpl.lettering_fonts?.sfx_font || 'smiley_sans',
    best_for_text: (tpl.best_for || []).join('、'),
    tags_text: (tpl.tags || []).join(', '),
    palette: tpl.palette && tpl.palette.length >= 2 ? [...tpl.palette] : ['#6366f1', '#ec4899', '#38bdf8', '#f8fafc'],
    accent_gradient:
      tpl.accent_gradient && tpl.accent_gradient.length >= 2
        ? [tpl.accent_gradient[0], tpl.accent_gradient[1]]
        : ['#6366f1', '#8b5cf6'],
  };
}

function draftToPayload(draft: StyleDraft): Record<string, unknown> {
  const splitList = (s: string) =>
    s
      .split(/[,，、;；\n]+/)
      .map((x) => x.trim())
      .filter(Boolean);
  return {
    name: draft.name.trim() || '自定义画风模板',
    subtitle: draft.subtitle.trim(),
    tagline: draft.tagline.trim(),
    category: draft.category || 'custom',
    badge: draft.badge.trim() || '自定义',
    base_style_preset: draft.base_style_preset || 'full_color_anime',
    color_mode: draft.color_mode || 'full_color',
    reading_direction: draft.reading_direction,
    text_orientation: draft.text_orientation,
    enable_pop_out: draft.enable_pop_out,
    bg_focus_strength: draft.bg_focus_strength,
    bg_dedetail_enabled: draft.bg_dedetail_enabled,
    is_anime_like: draft.is_anime_like,
    provider: draft.provider,
    architecture: draft.architecture,
    model: draft.model.trim(),
    clip_name: draft.clip_name.trim(),
    vae_name: draft.vae_name.trim(),
    steps: Number(draft.steps) || 34,
    cfg: Number(draft.cfg) || 3.2,
    sampler_name: draft.sampler_name || 'euler',
    scheduler: draft.scheduler || 'simple',
    flow_shift: draft.architecture === 'moss_image' ? (draft.flow_shift ?? 5.0) : null,
    loras: draft.loras.map((l) => ({
      name: l.name,
      strength: Number(l.strength),
      enabled: l.enabled !== false,
      role: l.role || 'style',
      ...(l.trigger ? { trigger: l.trigger } : {}),
    })),
    style_prompt_natural: draft.style_prompt_natural.trim(),
    style_tags_danbooru: draft.style_tags_danbooru.trim(),
    style_negative_prompt: draft.style_negative_prompt.trim(),
    lettering_fonts: {
      speech_font: draft.speech_font,
      narration_font: draft.narration_font,
      sfx_font: draft.sfx_font,
    },
    best_for: splitList(draft.best_for_text),
    tags: splitList(draft.tags_text),
    palette: draft.palette,
    accent_gradient: draft.accent_gradient,
  };
}

function shortAssetName(raw: string): string {
  return String(raw || '')
    .replace(/\\/g, '/')
    .split('/')
    .pop()
    ?.replace(/\.safetensors$/i, '') || raw;
}

function archBadgeLabel(arch?: string, provider?: string): string {
  if (provider === 'external_api') return '外部 API';
  const a = String(arch || '').toLowerCase();
  if (a === 'moss_image') return 'MOSS-Image';
  if (a === 'anima') return 'Anima';
  if (a === 'sdxl') return 'SDXL';
  if (a === 'flux') return 'Flux';
  return a || 'ComfyUI';
}

export const StyleTemplatesPanel: React.FC<StyleTemplatesPanelProps> = ({
  open,
  initialTemplateId = null,
  initialAction = 'browse',
  activeProject,
  backends,
  onTemplatesChanged,
  onApplied,
  onOpenLoraHub,
  onToast,
}) => {
  const [templates, setTemplates] = useState<StyleTemplate[]>([]);
  const [categories, setCategories] = useState<StyleTemplateCategoryInfo[]>([]);
  const [loading, setLoading] = useState(false);
  const [categoryFilter, setCategoryFilter] = useState<string>('all');
  const [searchQuery, setSearchQuery] = useState('');
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [draft, setDraft] = useState<StyleDraft | null>(null);
  const [dirty, setDirty] = useState(false);
  const [busyKey, setBusyKey] = useState('');
  const [recompileOnApply, setRecompileOnApply] = useState(true);
  const [loraToAdd, setLoraToAdd] = useState('');
  const [copiedKey, setCopiedKey] = useState('');

  const initActionRanRef = useRef(false);

  const selectedTemplate = useMemo(
    () => templates.find((t) => t.id === selectedId) || null,
    [templates, selectedId],
  );

  const comfyLoras = backends?.comfyui.loras || [];
  const comfyModels = backends?.comfyui.models || [MOSS_IMAGE_DEFAULTS.model, ANIMA_DEFAULTS.model];
  const samplers = backends?.comfyui.samplers || ['euler', 'er_sde', 'euler_ancestral', 'dpmpp_2m'];
  const schedulers = backends?.comfyui.schedulers || ['simple', 'normal', 'karras', 'sgm_uniform'];

  const isLoraInstalledLocally = useCallback(
    (lora: StyleTemplateLoraItem): boolean => {
      if (typeof lora.installed === 'boolean') return lora.installed;
      const needle = shortAssetName(lora.name).toLowerCase();
      return comfyLoras.some(
        (cl) =>
          cl.name.toLowerCase() === lora.name.toLowerCase() ||
          shortAssetName(cl.name).toLowerCase() === needle ||
          cl.display_name.toLowerCase() === needle,
      );
    },
    [comfyLoras],
  );

  const loadList = useCallback(
    async (preferId?: string | null) => {
      setLoading(true);
      try {
        const res = await listStyleTemplates();
        const list = res.templates || [];
        setTemplates(list);
        setCategories(res.categories || []);
        onTemplatesChanged?.(list);

        const targetId = preferId !== undefined ? preferId : selectedId;
        const hit = targetId ? list.find((t) => t.id === targetId) : null;
        const pick = hit || list[0] || null;
        setSelectedId(pick?.id || null);
        setDraft(pick ? templateToDraft(pick) : null);
        setDirty(false);
      } catch (e) {
        onToast(`加载画风模板库失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
      } finally {
        setLoading(false);
      }
    },
    [onTemplatesChanged, onToast, selectedId],
  );

  useEffect(() => {
    if (!open) {
      initActionRanRef.current = false;
      return;
    }
    void loadList(initialTemplateId);
  }, [open, initialTemplateId]);

  const handleSelect = (tpl: StyleTemplate) => {
    setSelectedId(tpl.id);
    setDraft(templateToDraft(tpl));
    setDirty(false);
  };

  const handleCreateCustom = useCallback(async () => {
    setBusyKey('create');
    try {
      const res = await createStyleTemplate({
        name: `我的自定义画风 ${templates.filter((t) => !t.is_builtin).length + 1}`,
        subtitle: '自定义模型 / LoRA / 三轨提示词配方',
        tagline: '自由组合本地或下载的模型、风格 LoRA 与提示词',
        category: 'custom',
        badge: '自定义',
        base_style_preset: 'full_color_anime',
        color_mode: 'full_color',
        reading_direction: 'rtl',
        text_orientation: 'vertical',
        provider: 'comfyui',
        architecture: 'moss_image',
        model: MOSS_IMAGE_DEFAULTS.model,
        clip_name: MOSS_IMAGE_DEFAULTS.clip_name,
        vae_name: MOSS_IMAGE_DEFAULTS.vae_name,
        steps: MOSS_IMAGE_DEFAULTS.steps,
        cfg: MOSS_IMAGE_DEFAULTS.cfg,
        sampler_name: MOSS_IMAGE_DEFAULTS.sampler_name,
        scheduler: MOSS_IMAGE_DEFAULTS.scheduler,
        flow_shift: MOSS_IMAGE_DEFAULTS.flow_shift,
        loras: [],
        style_prompt_natural: 'Refined full-color Japanese commercial manga illustration with clean G-pen lineart and crisp cel shading',
        style_tags_danbooru: 'masterpiece, best quality, full color, clean ink lineart, cel shading',
        style_negative_prompt: '3d render, photorealistic, blurry, lowres, watermark',
        lettering_fonts: { speech_font: 'chill_round', narration_font: 'lxgw_wenkai', sfx_font: 'smiley_sans' },
      });
      const created = unwrapStyleTemplate(res);
      setCategoryFilter('all');
      await loadList(created.id);
      onToast(`已新建自定义画风模板「${created.name}」`, 'success');
    } catch (e) {
      onToast(`新建画风模板失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
    } finally {
      setBusyKey('');
    }
  }, [loadList, onToast, templates]);

  const handleSaveFromCurrentProject = useCallback(async () => {
    if (!activeProject) {
      onToast('请先打开一个漫画工程，再保存其画风为模板。', 'info');
      return;
    }
    setBusyKey('from_project');
    try {
      const res = await saveStyleTemplateFromProject(activeProject.id, {
        name: `${activeProject.title} · 画风模板`,
        category: 'custom',
      });
      const saved = unwrapStyleTemplate(res);
      setCategoryFilter('all');
      await loadList(saved.id);
      onToast(`已将当前工程画风保存为模板「${saved.name}」`, 'success');
    } catch (e) {
      onToast(`从当前工程保存画风失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
    } finally {
      setBusyKey('');
    }
  }, [activeProject, loadList, onToast]);

  // Trigger optional one-shot entry action when opened directly from StyleLockStudioCard ("存为画风模板")
  useEffect(() => {
    if (!open || loading || initActionRanRef.current) return;
    if (initialAction === 'create') {
      initActionRanRef.current = true;
      void handleCreateCustom();
    } else if (initialAction === 'save_from_project' && activeProject) {
      initActionRanRef.current = true;
      void handleSaveFromCurrentProject();
    }
  }, [open, loading, initialAction, activeProject, handleCreateCustom, handleSaveFromCurrentProject]);

  const handleClone = async () => {
    if (!selectedTemplate) return;
    setBusyKey('clone');
    try {
      const res = await cloneStyleTemplate(selectedTemplate.id, {
        name: `${selectedTemplate.name}（微调版）`,
      });
      const cloned = unwrapStyleTemplate(res);
      await loadList(cloned.id);
      onToast(`已复制为可编辑自定义模板「${cloned.name}」`, 'success');
    } catch (e) {
      onToast(`复制画风模板失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
    } finally {
      setBusyKey('');
    }
  };

  const handleSaveDraft = async () => {
    if (!selectedTemplate || !draft || selectedTemplate.is_builtin) return;
    setBusyKey('save');
    try {
      const res = await updateStyleTemplate(selectedTemplate.id, draftToPayload(draft));
      const updated = unwrapStyleTemplate(res);
      await loadList(updated.id);
      onToast(`已保存画风模板「${updated.name}」`, 'success');
    } catch (e) {
      onToast(`保存画风模板失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
    } finally {
      setBusyKey('');
    }
  };

  const handleDeleteCustom = async () => {
    if (!selectedTemplate || selectedTemplate.is_builtin) return;
    setBusyKey('delete');
    try {
      const name = selectedTemplate.name;
      await deleteStyleTemplate(selectedTemplate.id);
      await loadList(null);
      onToast(`已删除自定义画风模板「${name}」`, 'info');
    } catch (e) {
      onToast(`删除画风模板失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
    } finally {
      setBusyKey('');
    }
  };

  const handleApplyToProject = async () => {
    if (!selectedTemplate || !activeProject) return;
    setBusyKey('apply');
    try {
      const res = await applyStyleTemplateToProject(selectedTemplate.id, {
        project_id: activeProject.id,
        recompile_prompts: recompileOnApply,
        recompose: false,
      });
      await onApplied?.(activeProject.id, res.template || selectedTemplate);
      onToast(
        `已将画风模板「${selectedTemplate.name}」套用到「${activeProject.title}」${
          res.recompiled_count ? `（已重编译 ${res.recompiled_count} 格提示词）` : ''
        }！`,
        'success',
      );
    } catch (e) {
      onToast(`套用画风模板失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
    } finally {
      setBusyKey('');
    }
  };

  const patchDraft = (patch: Partial<StyleDraft>) => {
    setDraft((prev) => (prev ? { ...prev, ...patch } : prev));
    setDirty(true);
  };

  const handleSwitchArch = (nextArch: ComfyArchitecture) => {
    if (nextArch === 'moss_image') {
      patchDraft({
        architecture: nextArch,
        model: MOSS_IMAGE_DEFAULTS.model,
        clip_name: MOSS_IMAGE_DEFAULTS.clip_name,
        vae_name: MOSS_IMAGE_DEFAULTS.vae_name,
        steps: MOSS_IMAGE_DEFAULTS.steps,
        cfg: MOSS_IMAGE_DEFAULTS.cfg,
        sampler_name: MOSS_IMAGE_DEFAULTS.sampler_name,
        scheduler: MOSS_IMAGE_DEFAULTS.scheduler,
        flow_shift: MOSS_IMAGE_DEFAULTS.flow_shift,
      });
    } else if (nextArch === 'anima') {
      patchDraft({
        architecture: nextArch,
        model: ANIMA_DEFAULTS.model,
        clip_name: ANIMA_DEFAULTS.clip_name,
        vae_name: ANIMA_DEFAULTS.vae_name,
        steps: ANIMA_DEFAULTS.steps,
        cfg: ANIMA_DEFAULTS.cfg,
        sampler_name: ANIMA_DEFAULTS.sampler_name,
        scheduler: ANIMA_DEFAULTS.scheduler,
        flow_shift: null,
      });
    } else {
      patchDraft({ architecture: nextArch, flow_shift: null });
    }
  };

  const copyText = async (key: string, txt: string) => {
    try {
      await navigator.clipboard.writeText(txt);
      setCopiedKey(key);
      window.setTimeout(() => setCopiedKey(''), 1500);
    } catch {
      // ignore clipboard denial in headless
    }
  };

  const categoryChips = useMemo(() => {
    const base: { id: string; label: string }[] = [{ id: 'all', label: '全部画风' }];
    const seen = new Set<string>(['all']);
    const orderedIds =
      categories.length > 0
        ? categories.map((c) => c.id)
        : ['jp_bw', 'full_color_webtoon', 'guofeng_watercolor', 'western_euro', 'scifi_dark', 'fantasy_cute'];
    for (const cid of orderedIds) {
      if (seen.has(cid)) continue;
      seen.add(cid);
      const fromApi = categories.find((c) => c.id === cid);
      base.push({ id: cid, label: fromApi?.label || STYLE_CATEGORY_LABELS[cid] || cid });
    }
    if (!seen.has('custom')) {
      base.push({ id: 'custom', label: '我的自定义' });
    }
    return base;
  }, [categories]);

  const filteredTemplates = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return templates.filter((t) => {
      if (categoryFilter === 'custom') {
        if (t.is_builtin) return false;
      } else if (categoryFilter !== 'all' && t.category !== categoryFilter) {
        return false;
      }
      if (!q) return true;
      return (
        t.name.toLowerCase().includes(q) ||
        (t.subtitle || '').toLowerCase().includes(q) ||
        (t.tagline || '').toLowerCase().includes(q) ||
        (t.tags || []).some((x) => x.toLowerCase().includes(q)) ||
        (t.best_for || []).some((x) => x.toLowerCase().includes(q)) ||
        t.id.toLowerCase().includes(q)
      );
    });
  }, [templates, categoryFilter, searchQuery]);

  const isReadonly = Boolean(selectedTemplate?.is_builtin);

  return (
    <div data-testid="style-templates-panel" className="flex-1 min-h-0 flex flex-col lg:flex-row overflow-hidden">
      {/* LEFT PANE: Categorized Style Template Gallery */}
      <aside
        data-testid="style-templates-gallery"
        className="w-full lg:w-[340px] xl:w-[370px] shrink-0 border-b lg:border-b-0 lg:border-r border-studio-border bg-studio-app/40 flex flex-col min-h-[210px] lg:min-h-0 max-h-[36vh] lg:max-h-none"
      >
        <div className="p-3 border-b border-studio-border space-y-2.5 shrink-0">
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              data-testid="style-tpl-create-btn"
              disabled={Boolean(busyKey)}
              onClick={() => void handleCreateCustom()}
              className="flex-1 h-8 px-2.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-semibold flex items-center justify-center gap-1 shadow-sm disabled:opacity-50"
            >
              {busyKey === 'create' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Plus className="w-3.5 h-3.5" />}
              <span>新建画风模板</span>
            </button>
            <button
              type="button"
              data-testid="style-tpl-save-from-project-btn"
              disabled={Boolean(busyKey) || !activeProject}
              onClick={() => void handleSaveFromCurrentProject()}
              title={activeProject ? `从当前工程「${activeProject.title}」提取画风、模型、LoRA 与字体保存为模板` : '请先打开一个工程'}
              className="h-8 px-2.5 rounded-lg bg-studio-surface hover:bg-studio-hover border border-studio-border text-xs font-medium text-studio-text flex items-center gap-1 disabled:opacity-40 shrink-0"
            >
              {busyKey === 'from_project' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Save className="w-3.5 h-3.5 studio-accent-text" />}
              <span>存当前工程</span>
            </button>
            <button
              type="button"
              onClick={() => void loadList()}
              title="刷新画风模板库"
              className="w-8 h-8 rounded-lg bg-studio-surface hover:bg-studio-hover border border-studio-border flex items-center justify-center text-studio-secondary hover:text-studio-text shrink-0"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
            </button>
          </div>

          <div className="relative">
            <Search className="w-3.5 h-3.5 text-studio-muted absolute left-2.5 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              data-testid="style-tpl-search-input"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="搜索画风、题材、模型或标签…"
              className="studio-input w-full h-8 pl-8 pr-2.5 text-xs"
            />
          </div>

          <div className="flex flex-wrap gap-1">
            {categoryChips.map((cat) => {
              const active = categoryFilter === cat.id;
              return (
                <button
                  key={cat.id}
                  type="button"
                  data-testid={`style-tpl-cat-${cat.id}`}
                  aria-pressed={active}
                  onClick={() => setCategoryFilter(cat.id)}
                  className={`h-6 px-2 rounded-md text-[10.5px] font-medium border transition ${
                    active
                      ? 'studio-badge-indigo border-indigo-500/50 font-semibold'
                      : 'bg-studio-panel hover:bg-studio-hover border-studio-border text-studio-secondary hover:text-studio-text'
                  }`}
                >
                  {cat.label}
                </button>
              );
            })}
          </div>
        </div>

        <div className="flex-1 overflow-y-auto studio-scroll p-2.5 space-y-2">
          {loading && templates.length === 0 ? (
            <div className="py-10 flex items-center justify-center text-xs text-studio-muted gap-2">
              <Loader2 className="w-4 h-4 animate-spin" />
              <span>正在加载 12+ 主流漫风配方…</span>
            </div>
          ) : filteredTemplates.length === 0 ? (
            <div className="py-10 text-center text-xs text-studio-muted space-y-1">
              <div>未找到匹配的画风模板</div>
              <button
                type="button"
                onClick={() => {
                  setCategoryFilter('all');
                  setSearchQuery('');
                }}
                className="studio-accent-text hover:underline text-[11px]"
              >
                重置筛选条件
              </button>
            </div>
          ) : (
            filteredTemplates.map((tpl) => {
              const selected = tpl.id === selectedId;
              const grad =
                tpl.accent_gradient && tpl.accent_gradient.length >= 2
                  ? tpl.accent_gradient
                  : tpl.palette && tpl.palette.length >= 2
                    ? [tpl.palette[0], tpl.palette[1]]
                    : ['#4f46e5', '#8b5cf6'];
              const artUrl = tpl.preview_url || STYLE_TEMPLATE_PREVIEW_ART[tpl.id] || '';
              const activeLoras = (tpl.loras || []).filter((l) => l.enabled !== false);
              const allLorasReady = activeLoras.every((l) => isLoraInstalledLocally(l));
              const hasDownloads = (tpl.recommended_downloads || []).length > 0;

              return (
                <button
                  key={tpl.id}
                  type="button"
                  data-testid={`style-tpl-card-${tpl.id}`}
                  onClick={() => handleSelect(tpl)}
                  className={`w-full rounded-xl border text-left overflow-hidden transition ${
                    selected
                      ? 'border-indigo-500 ring-2 ring-indigo-500/35 bg-studio-surface shadow-sm'
                      : 'border-studio-border bg-studio-panel/80 hover:bg-studio-surface hover:border-studio-borderStrong'
                  }`}
                >
                  {/* Visual Strip */}
                  <div
                    className="relative h-14 px-2.5 py-1.5 flex items-start justify-between overflow-hidden"
                    style={{ background: `linear-gradient(130deg, ${grad[0]} 0%, ${grad[1]} 100%)` }}
                  >
                    {artUrl && (
                      <img
                        src={artUrl}
                        alt={tpl.name}
                        loading="lazy"
                        className="absolute inset-0 w-full h-full object-cover opacity-80"
                      />
                    )}
                    <div className="absolute inset-0 bg-gradient-to-t from-black/70 via-black/25 to-black/20" />
                    <div className="relative z-10 flex items-center gap-1">
                      <span className="px-1.5 py-0.5 rounded-full bg-black/50 text-[9.5px] font-semibold text-white border border-white/15">
                        {tpl.is_builtin ? tpl.badge || '内置' : '自定义'}
                      </span>
                      <span className="px-1.5 py-0.5 rounded-full bg-indigo-600/80 text-[9.5px] font-mono font-semibold text-white">
                        {archBadgeLabel(tpl.architecture, tpl.provider)}
                      </span>
                    </div>
                    <div className="relative z-10 flex items-center gap-0.5 self-end">
                      {(tpl.palette || []).slice(0, 4).map((hex, i) => (
                        <span
                          key={i}
                          className="w-2.5 h-2.5 rounded-full border border-white/60"
                          style={{ backgroundColor: hex }}
                        />
                      ))}
                    </div>
                  </div>

                  {/* Card Body */}
                  <div className="p-2.5 space-y-1">
                    <div className="flex items-center justify-between gap-1.5">
                      <span className="text-xs font-semibold text-studio-text truncate">{tpl.name}</span>
                      {selected && <Check className="w-3.5 h-3.5 text-indigo-500 shrink-0" />}
                    </div>
                    <p className="text-[10.5px] text-studio-secondary line-clamp-1">
                      {tpl.tagline || tpl.subtitle || tpl.style_prompt_natural}
                    </p>
                    <div className="flex items-center justify-between gap-1.5 pt-0.5 text-[10px]">
                      <span className={allLorasReady ? 'studio-emerald-text font-medium' : 'studio-amber-text font-medium'}>
                        {activeLoras.length === 0
                          ? '纯提示词 · 开箱即用'
                          : allLorasReady
                            ? `${activeLoras.length} LoRA 已就绪`
                            : `${activeLoras.length} LoRA（含可下载）`}
                      </span>
                      {hasDownloads && (
                        <span className="text-studio-muted font-mono">
                          +{tpl.recommended_downloads!.length} 扩展
                        </span>
                      )}
                    </div>
                  </div>
                </button>
              );
            })
          )}
        </div>
      </aside>

      {/* RIGHT PANE: Full Recipe Inspector & Custom Editor */}
      <section
        data-testid="style-templates-inspector"
        className="flex-1 min-w-0 flex flex-col overflow-hidden bg-studio-panel"
      >
        {!selectedTemplate || !draft ? (
          <div className="flex-1 flex flex-col items-center justify-center text-center p-6 text-studio-muted space-y-2">
            <Palette className="w-10 h-10 opacity-45" />
            <div className="text-sm font-medium text-studio-text">请选择左侧画风模板，或新建自定义画风配方</div>
          </div>
        ) : (
          <>
            {/* Sticky Action Header */}
            <div className="px-5 py-3 border-b border-studio-border flex items-center justify-between gap-3 flex-wrap shrink-0 bg-studio-surface/55">
              <div className="min-w-0 space-y-0.5">
                <div className="flex items-center gap-2 flex-wrap">
                  <h3 className="text-sm font-bold text-studio-text truncate">{selectedTemplate.name}</h3>
                  <span
                    className={`px-1.5 py-0.5 rounded text-[10px] font-semibold ${
                      isReadonly ? 'studio-badge-indigo' : 'studio-badge-emerald'
                    }`}
                  >
                    {isReadonly ? '内置商业配方' : '自定义模板'}
                  </span>
                  {selectedTemplate.is_anime_like === false && (
                    <span className="px-1.5 py-0.5 rounded studio-badge-amber text-[10px] font-semibold">
                      非日漫独立防漂移护盾
                    </span>
                  )}
                </div>
                <p className="text-[11px] text-studio-secondary truncate">
                  {selectedTemplate.subtitle || selectedTemplate.tagline}
                </p>
              </div>

              <div className="flex items-center gap-2 flex-wrap shrink-0">
                <button
                  type="button"
                  data-testid="style-tpl-clone-btn"
                  disabled={Boolean(busyKey)}
                  onClick={() => void handleClone()}
                  className="h-8 px-3 rounded-lg bg-studio-surface hover:bg-studio-hover border border-studio-border text-xs font-medium text-studio-text flex items-center gap-1.5 disabled:opacity-50"
                >
                  {busyKey === 'clone' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Copy className="w-3.5 h-3.5" />}
                  <span>复制并微调</span>
                </button>

                {!isReadonly && (
                  <>
                    <button
                      type="button"
                      data-testid="style-tpl-save-btn"
                      disabled={Boolean(busyKey) || !dirty}
                      onClick={() => void handleSaveDraft()}
                      className="h-8 px-3 rounded-lg studio-soft-indigo-btn text-xs font-semibold flex items-center gap-1.5 disabled:opacity-45"
                    >
                      {busyKey === 'save' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Save className="w-3.5 h-3.5" />}
                      <span>保存修改</span>
                    </button>
                    <button
                      type="button"
                      data-testid="style-tpl-delete-btn"
                      disabled={Boolean(busyKey)}
                      onClick={() => void handleDeleteCustom()}
                      className="h-8 px-2.5 rounded-lg studio-danger-btn text-xs font-medium flex items-center gap-1 disabled:opacity-50"
                      title="删除自定义画风模板"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                      <span>删除</span>
                    </button>
                  </>
                )}

                <button
                  type="button"
                  data-testid="style-tpl-apply-btn"
                  disabled={Boolean(busyKey) || !activeProject}
                  onClick={() => void handleApplyToProject()}
                  title={activeProject ? `将此画风、模型、LoRA、字体与提示词套用到「${activeProject.title}」` : '请先打开一个工程'}
                  className="h-8 px-3.5 rounded-lg bg-gradient-to-r from-indigo-600 to-violet-600 hover:from-indigo-500 hover:to-violet-500 text-white text-xs font-semibold flex items-center gap-1.5 shadow-sm disabled:opacity-45"
                >
                  {busyKey === 'apply' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Sparkles className="w-3.5 h-3.5" />}
                  <span>套用到当前项目</span>
                </button>
              </div>
            </div>

            {/* Scrollable Detail & Editor Body */}
            <div className="flex-1 min-h-0 overflow-y-auto studio-scroll p-5 space-y-4">
              {/* Apply options + Built-in notice */}
              <div className="flex items-center justify-between gap-3 flex-wrap rounded-xl bg-studio-surface/75 border border-studio-border px-3.5 py-2.5 text-[11px]">
                <div className="text-studio-secondary">
                  {isReadonly
                    ? '内置主流漫风配方开箱即用；点击右上角「复制并微调」即可解锁全部模型、LoRA 与提示词编辑权限。'
                    : '自定义画风模板已解锁全量编辑，修改后点击「保存修改」永久持久化至本地模板库。'}
                </div>
                {activeProject && (
                  <label className="flex items-center gap-1.5 text-studio-text cursor-pointer shrink-0">
                    <input
                      type="checkbox"
                      checked={recompileOnApply}
                      onChange={(e) => setRecompileOnApply(e.target.checked)}
                      className="w-3.5 h-3.5 accent-indigo-500 rounded"
                    />
                    <span>套用时同步重编译所有分格提示词</span>
                  </label>
                )}
              </div>

              {/* Best For + Empirical Caveats */}
              {((selectedTemplate.best_for || []).length > 0 || (selectedTemplate.caveats || []).length > 0) && (
                <div className="rounded-xl bg-studio-surface/65 border border-studio-border p-3.5 space-y-2 text-[11px]">
                  {(selectedTemplate.best_for || []).length > 0 && (
                    <div className="flex items-center gap-1.5 flex-wrap">
                      <span className="font-semibold text-studio-text">最契合题材：</span>
                      {selectedTemplate.best_for.map((bf) => (
                        <span key={bf} className="px-2 py-0.5 rounded-full studio-badge-indigo text-[10.5px]">
                          {bf}
                        </span>
                      ))}
                    </div>
                  )}
                  {(selectedTemplate.caveats || []).length > 0 && (
                    <div className="rounded-lg bg-amber-500/10 border border-amber-500/30 px-2.5 py-2 space-y-1">
                      <div className="font-semibold text-amber-600 dark:text-amber-400 flex items-center gap-1">
                        <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
                        <span>实测避坑与权重建议</span>
                      </div>
                      {selectedTemplate.caveats!.map((cv, i) => (
                        <div key={i} className="text-studio-secondary leading-relaxed">
                          • {cv}
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}

              {/* Basic Metadata (Editable on custom) */}
              {!isReadonly && (
                <div className="rounded-xl bg-studio-surface/75 border border-studio-border p-3.5 space-y-2.5">
                  <div className="text-xs font-semibold text-studio-text">基础信息与版式设定</div>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                    <div>
                      <label className="text-[10.5px] text-studio-muted block mb-1">模板名称</label>
                      <input
                        type="text"
                        data-testid="style-tpl-name-input"
                        value={draft.name}
                        onChange={(e) => patchDraft({ name: e.target.value })}
                        className="studio-input w-full h-8 px-2.5 text-xs"
                      />
                    </div>
                    <div>
                      <label className="text-[10.5px] text-studio-muted block mb-1">画风分类</label>
                      <select
                        value={draft.category}
                        onChange={(e) => patchDraft({ category: e.target.value })}
                        className="studio-select w-full h-8 px-2 text-xs"
                      >
                        {Object.entries(STYLE_CATEGORY_LABELS)
                          .filter(([k]) => k !== 'all')
                          .map(([k, lbl]) => (
                            <option key={k} value={k}>
                              {lbl}
                            </option>
                          ))}
                      </select>
                    </div>
                  </div>
                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5">
                    <div>
                      <label className="text-[10.5px] text-studio-muted block mb-1">色彩模式</label>
                      <select
                        value={draft.color_mode}
                        onChange={(e) => patchDraft({ color_mode: e.target.value })}
                        className="studio-select w-full h-8 px-2 text-xs"
                      >
                        {COLOR_MODE_OPTIONS.map((c) => (
                          <option key={c.id} value={c.id}>
                            {c.label}
                          </option>
                        ))}
                      </select>
                    </div>
                    <div>
                      <label className="text-[10.5px] text-studio-muted block mb-1">翻页方向</label>
                      <select
                        value={draft.reading_direction}
                        onChange={(e) => patchDraft({ reading_direction: e.target.value as 'rtl' | 'ltr' })}
                        className="studio-select w-full h-8 px-2 text-xs"
                      >
                        <option value="rtl">右翻 (RTL 日漫)</option>
                        <option value="ltr">左翻 (LTR 条漫/美漫/欧漫)</option>
                      </select>
                    </div>
                    <div>
                      <label className="text-[10.5px] text-studio-muted block mb-1">对白排版</label>
                      <select
                        value={draft.text_orientation}
                        onChange={(e) => patchDraft({ text_orientation: e.target.value as 'vertical' | 'horizontal' })}
                        className="studio-select w-full h-8 px-2 text-xs"
                      >
                        <option value="vertical">竖排中文 (传统日漫)</option>
                        <option value="horizontal">横排中文 (条漫/美漫/欧漫)</option>
                      </select>
                    </div>
                  </div>
                  <div className="flex items-center gap-4 flex-wrap pt-1 text-[11px]">
                    <label className="flex items-center gap-1.5 cursor-pointer text-studio-text">
                      <input
                        type="checkbox"
                        checked={draft.bg_dedetail_enabled}
                        onChange={(e) => patchDraft({ bg_dedetail_enabled: e.target.checked })}
                        className="w-3.5 h-3.5 accent-indigo-500 rounded"
                      />
                      <span>默认开启 BiRefNet 仅背景降细节</span>
                    </label>
                    <label className="flex items-center gap-1.5 cursor-pointer text-studio-text">
                      <input
                        type="checkbox"
                        checked={draft.is_anime_like}
                        onChange={(e) => patchDraft({ is_anime_like: e.target.checked })}
                        className="w-3.5 h-3.5 accent-indigo-500 rounded"
                      />
                      <span>属于日系二次元画风（取消勾选将关闭日漫偏置护盾，适合美漫/欧漫/厚涂）</span>
                    </label>
                  </div>
                </div>
              )}

              {/* Engine, Base Model & Installed LoRA Stack */}
              <div className="rounded-xl bg-studio-surface/75 border border-studio-border p-3.5 space-y-3">
                <div className="flex items-center justify-between gap-2 flex-wrap">
                  <div className="text-xs font-semibold text-studio-text flex items-center gap-1.5">
                    <ShieldCheck className="w-4 h-4 studio-accent-text" />
                    <span>模型架构、底模与 Style LoRA 配方</span>
                  </div>
                  {onOpenLoraHub && (
                    <button
                      type="button"
                      onClick={() => onOpenLoraHub({ architecture: String(draft.architecture || 'moss_image') })}
                      className="h-6 px-2 rounded-md studio-soft-indigo-btn text-[10.5px] font-medium flex items-center gap-1"
                    >
                      <FolderDown className="w-3 h-3" />
                      <span>打开 LoRA Hub 管理/下载</span>
                    </button>
                  )}
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5 text-xs">
                  <div>
                    <label className="text-[10.5px] text-studio-muted block mb-1">模型架构</label>
                    {isReadonly ? (
                      <div className="h-8 px-2.5 rounded-lg bg-studio-panel border border-studio-border flex items-center font-mono text-studio-text">
                        {archBadgeLabel(draft.architecture, draft.provider)} ({draft.architecture})
                      </div>
                    ) : (
                      <select
                        value={draft.architecture}
                        onChange={(e) => handleSwitchArch(e.target.value as ComfyArchitecture)}
                        className="studio-select w-full h-8 px-2 text-xs"
                      >
                        <option value="moss_image">MOSS-Image (长文本/多主体)</option>
                        <option value="anima">Anima DiT (主力日漫/黑白)</option>
                        <option value="sdxl">SDXL / Illustrious</option>
                        <option value="flux">Flux</option>
                        <option value="custom">Custom</option>
                      </select>
                    )}
                  </div>
                  <div>
                    <label className="text-[10.5px] text-studio-muted block mb-1">底模文件</label>
                    {isReadonly ? (
                      <div
                        className="h-8 px-2.5 rounded-lg bg-studio-panel border border-studio-border flex items-center justify-between gap-1 font-mono text-[11px] text-studio-text"
                        title={draft.model}
                      >
                        <span className="truncate">{shortAssetName(draft.model)}</span>
                        {selectedTemplate.model_installed !== false && (
                          <span className="px-1.5 py-0.5 rounded studio-badge-emerald text-[9.5px] font-sans shrink-0">
                            本机就绪
                          </span>
                        )}
                      </div>
                    ) : (
                      <select
                        value={draft.model}
                        onChange={(e) => patchDraft({ model: e.target.value })}
                        className="studio-select w-full h-8 px-2 text-xs font-mono"
                      >
                        {!comfyModels.includes(draft.model) && <option value={draft.model}>{draft.model}</option>}
                        {comfyModels.map((m) => (
                          <option key={m} value={m}>
                            {shortAssetName(m)}
                          </option>
                        ))}
                      </select>
                    )}
                  </div>
                </div>

                {/* Sampling Parameters */}
                <div className="grid grid-cols-2 sm:grid-cols-5 gap-2 text-[11px]">
                  <div>
                    <label className="text-[10px] text-studio-muted block mb-0.5">Steps</label>
                    <input
                      type="number"
                      disabled={isReadonly}
                      value={draft.steps}
                      onChange={(e) => patchDraft({ steps: parseInt(e.target.value, 10) || 30 })}
                      className="studio-input w-full h-7 px-2 font-mono text-xs disabled:opacity-75"
                    />
                  </div>
                  <div>
                    <label className="text-[10px] text-studio-muted block mb-0.5">CFG</label>
                    <input
                      type="number"
                      step={0.1}
                      disabled={isReadonly}
                      value={draft.cfg}
                      onChange={(e) => patchDraft({ cfg: parseFloat(e.target.value) || 3.2 })}
                      className="studio-input w-full h-7 px-2 font-mono text-xs disabled:opacity-75"
                    />
                  </div>
                  <div>
                    <label className="text-[10px] text-studio-muted block mb-0.5">Sampler</label>
                    <select
                      disabled={isReadonly}
                      value={draft.sampler_name}
                      onChange={(e) => patchDraft({ sampler_name: e.target.value })}
                      className="studio-select w-full h-7 px-1.5 font-mono text-[11px] disabled:opacity-75"
                    >
                      {!samplers.includes(draft.sampler_name) && (
                        <option value={draft.sampler_name}>{draft.sampler_name}</option>
                      )}
                      {samplers.map((s) => (
                        <option key={s} value={s}>
                          {s}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label className="text-[10px] text-studio-muted block mb-0.5">Scheduler</label>
                    <select
                      disabled={isReadonly}
                      value={draft.scheduler}
                      onChange={(e) => patchDraft({ scheduler: e.target.value })}
                      className="studio-select w-full h-7 px-1.5 font-mono text-[11px] disabled:opacity-75"
                    >
                      {!schedulers.includes(draft.scheduler) && (
                        <option value={draft.scheduler}>{draft.scheduler}</option>
                      )}
                      {schedulers.map((s) => (
                        <option key={s} value={s}>
                          {s}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label className="text-[10px] text-studio-muted block mb-0.5">Flow Shift</label>
                    <input
                      type="number"
                      step={0.5}
                      disabled={isReadonly || draft.architecture !== 'moss_image'}
                      value={draft.flow_shift ?? ''}
                      placeholder="N/A"
                      onChange={(e) =>
                        patchDraft({ flow_shift: e.target.value ? parseFloat(e.target.value) : null })
                      }
                      className="studio-input w-full h-7 px-2 font-mono text-xs disabled:opacity-60"
                    />
                  </div>
                </div>

                {/* LoRA Stack */}
                <div className="space-y-2 pt-1 border-t border-studio-border/60">
                  <div className="text-[11px] font-semibold text-studio-secondary">
                    本地开箱即用 LoRA 组合（{draft.loras.length} 个）
                  </div>
                  {draft.loras.length === 0 ? (
                    <div className="text-[11px] text-studio-muted">
                      无强制 LoRA（纯底模 + 三轨风格提示词驱动，零色偏/零冲突）。
                    </div>
                  ) : (
                    <div className="space-y-1.5">
                      {draft.loras.map((lora, idx) => {
                        const installed = isLoraInstalledLocally(lora);
                        return (
                          <div
                            key={`${lora.name}-${idx}`}
                            className="rounded-lg bg-studio-panel border border-studio-border px-2.5 py-2 flex items-center justify-between gap-2 flex-wrap text-[11px]"
                          >
                            <div className="min-w-0 flex-1 space-y-0.5">
                              <div className="flex items-center gap-1.5 flex-wrap">
                                <span className="font-mono font-semibold text-studio-text truncate" title={lora.name}>
                                  {shortAssetName(lora.name)}
                                </span>
                                <span
                                  className={`px-1.5 py-0.5 rounded text-[9.5px] font-semibold ${
                                    installed ? 'studio-badge-emerald' : 'studio-badge-amber'
                                  }`}
                                >
                                  {installed ? '已装' : '未装'}
                                </span>
                                {lora.role && (
                                  <span className="px-1.5 py-0.5 rounded studio-badge-neutral text-[9.5px]">
                                    {lora.role}
                                  </span>
                                )}
                              </div>
                              {lora.trigger && (
                                <div className="text-[10px] text-studio-muted font-mono">
                                  Trigger: {lora.trigger}
                                </div>
                              )}
                            </div>

                            <div className="flex items-center gap-2 shrink-0">
                              <input
                                type="range"
                                disabled={isReadonly}
                                min={-1.0}
                                max={1.2}
                                step={0.05}
                                value={lora.strength}
                                onChange={(e) =>
                                  patchDraft({
                                    loras: draft.loras.map((x, i) =>
                                      i === idx ? { ...x, strength: parseFloat(e.target.value) } : x,
                                    ),
                                  })
                                }
                                className="studio-range w-20 disabled:opacity-60"
                              />
                              <span className="font-mono font-bold studio-accent-text w-10 text-right">
                                {lora.strength > 0 ? `+${lora.strength.toFixed(2)}` : lora.strength.toFixed(2)}
                              </span>
                              {!isReadonly && (
                                <button
                                  type="button"
                                  onClick={() =>
                                    patchDraft({ loras: draft.loras.filter((_, i) => i !== idx) })
                                  }
                                  className="text-studio-muted hover:text-rose-500"
                                >
                                  <Trash2 className="w-3.5 h-3.5" />
                                </button>
                              )}
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  )}

                  {!isReadonly && (
                    <div className="flex items-center gap-2 pt-1">
                      <select
                        value={loraToAdd}
                        onChange={(e) => setLoraToAdd(e.target.value)}
                        className="studio-select flex-1 h-7 px-2 text-[11px]"
                      >
                        <option value="">从本机 ComfyUI 添加风格 LoRA…</option>
                        {comfyLoras.map((l) => (
                          <option key={l.name} value={l.name}>
                            [{l.family}] {l.display_name}
                          </option>
                        ))}
                      </select>
                      <button
                        type="button"
                        disabled={!loraToAdd}
                        onClick={() => {
                          if (!loraToAdd) return;
                          if (!draft.loras.some((x) => x.name === loraToAdd)) {
                            patchDraft({
                              loras: [...draft.loras, { name: loraToAdd, strength: 0.45, enabled: true, role: 'style' }],
                            });
                          }
                          setLoraToAdd('');
                        }}
                        className="h-7 px-2.5 rounded-md studio-soft-indigo-btn text-[11px] font-medium flex items-center gap-1 disabled:opacity-40"
                      >
                        <Plus className="w-3 h-3" />
                        <span>挂载</span>
                      </button>
                    </div>
                  )}
                </div>

                {/* Optional Cloud Provider Uplift Note */}
                {selectedTemplate.cloud_uplift?.recommended && (
                  <div className="rounded-lg bg-cyan-500/10 border border-cyan-500/30 px-3 py-2 flex items-start gap-2 text-[11px]">
                    <Cloud className="w-4 h-4 text-cyan-500 shrink-0 mt-0.5" />
                    <div className="space-y-0.5">
                      <div className="font-semibold text-studio-text">
                        云端 API 可选提质推荐（{selectedTemplate.cloud_uplift.providers.join(' / ')}）
                      </div>
                      <p className="text-studio-secondary leading-relaxed">{selectedTemplate.cloud_uplift.note}</p>
                    </div>
                  </div>
                )}
              </div>

              {/* R9 #117: Curated Downloadable Upgrade LoRAs / Models */}
              {(selectedTemplate.recommended_downloads || []).length > 0 && (
                <div
                  data-testid="style-tpl-recommended-downloads"
                  className="rounded-xl bg-studio-surface/75 border border-studio-borderStrong p-3.5 space-y-2.5"
                >
                  <div className="flex items-center justify-between gap-2 flex-wrap">
                    <div className="text-xs font-semibold text-studio-text flex items-center gap-1.5">
                      <Download className="w-4 h-4 text-amber-500" />
                      <span>推荐扩展模型 / LoRA（可选下载升级画风上限）</span>
                    </div>
                    <span className="text-[10px] text-studio-muted">未下载时自动使用本机方案，零报错</span>
                  </div>

                  <div className="space-y-2">
                    {selectedTemplate.recommended_downloads!.map((dl, idx) => (
                      <div
                        key={`${dl.name}-${idx}`}
                        className="rounded-lg bg-studio-panel border border-studio-border p-2.5 space-y-1.5 text-[11px]"
                      >
                        <div className="flex items-center justify-between gap-2 flex-wrap">
                          <div className="flex items-center gap-1.5 flex-wrap min-w-0">
                            <span className="font-mono font-semibold text-studio-text truncate">{dl.name}</span>
                            <span className="px-1.5 py-0.5 rounded studio-badge-neutral text-[9.5px] uppercase font-mono">
                              {dl.kind}
                            </span>
                            <span className="px-1.5 py-0.5 rounded studio-badge-indigo text-[9.5px] font-mono">
                              {dl.architecture}
                            </span>
                            {dl.installed ? (
                              <span className="px-1.5 py-0.5 rounded studio-badge-emerald text-[9.5px] font-semibold inline-flex items-center gap-0.5">
                                <CheckCircle2 className="w-3 h-3" />
                                已安装
                              </span>
                            ) : (
                              <span className="px-1.5 py-0.5 rounded studio-badge-amber text-[9.5px] font-semibold">
                                可下载升级
                              </span>
                            )}
                          </div>

                          <div className="flex items-center gap-1.5 shrink-0">
                            {dl.source_url && (
                              <a
                                href={dl.source_url}
                                target="_blank"
                                rel="noreferrer"
                                className="h-6 px-2 rounded bg-studio-surface hover:bg-studio-hover border border-studio-border text-[10.5px] text-studio-text flex items-center gap-1"
                              >
                                <ExternalLink className="w-3 h-3" />
                                <span>源站</span>
                              </a>
                            )}
                            {dl.mirror_url && (
                              <a
                                href={dl.mirror_url}
                                target="_blank"
                                rel="noreferrer"
                                className="h-6 px-2 rounded bg-studio-surface hover:bg-studio-hover border border-studio-border text-[10.5px] text-studio-text flex items-center gap-1"
                              >
                                <ExternalLink className="w-3 h-3" />
                                <span>国内镜像</span>
                              </a>
                            )}
                            {onOpenLoraHub && dl.kind === 'lora' && (
                              <button
                                type="button"
                                data-testid="style-tpl-download-hub-btn"
                                onClick={() =>
                                  onOpenLoraHub({
                                    architecture: String(dl.architecture || draft.architecture),
                                    search: shortAssetName(dl.name),
                                  })
                                }
                                className="h-6 px-2 rounded studio-soft-indigo-btn text-[10.5px] font-semibold flex items-center gap-1"
                              >
                                <FolderDown className="w-3 h-3" />
                                <span>LoRA Hub</span>
                              </button>
                            )}
                          </div>
                        </div>

                        <p className="text-studio-secondary leading-relaxed">{dl.note}</p>

                        <div className="flex items-center gap-3 flex-wrap text-[10px] text-studio-muted font-mono">
                          <span>目标目录: {dl.target_dir}</span>
                          {typeof dl.strength === 'number' && <span>推荐权重: {dl.strength}</span>}
                          {dl.trigger && <span>触发词: {dl.trigger}</span>}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {/* 3-Track Style Prompt & Negative Recipe */}
              <div
                data-testid="style-tpl-prompts-section"
                className="rounded-xl bg-studio-surface/75 border border-studio-border p-3.5 space-y-3"
              >
                <div className="text-xs font-semibold text-studio-text">
                  三轨风格提示词与防漂移负向配方（直驱 MOSS / Anima / SDXL 编译器）
                </div>

                {/* Track A */}
                <div className="space-y-1">
                  <div className="flex items-center justify-between text-[11px]">
                    <span className="font-semibold text-studio-secondary">
                      轨道 A · MOSS / 云端自然语言风格描述 (`style_prompt_natural`)
                    </span>
                    <button
                      type="button"
                      onClick={() => void copyText('nat', draft.style_prompt_natural)}
                      className="text-[10.5px] text-studio-muted hover:text-studio-text flex items-center gap-1"
                    >
                      {copiedKey === 'nat' ? <Check className="w-3 h-3 text-emerald-500" /> : <ClipboardCopy className="w-3 h-3" />}
                      <span>{copiedKey === 'nat' ? '已复制' : '复制'}</span>
                    </button>
                  </div>
                  <textarea
                    rows={3}
                    data-testid="style-tpl-prompt-natural"
                    readOnly={isReadonly}
                    value={draft.style_prompt_natural}
                    onChange={(e) => patchDraft({ style_prompt_natural: e.target.value })}
                    className="studio-input w-full p-2.5 text-[11.5px] font-mono leading-relaxed resize-y read-only:opacity-85"
                  />
                </div>

                {/* Track B */}
                <div className="space-y-1">
                  <div className="flex items-center justify-between text-[11px]">
                    <span className="font-semibold text-studio-secondary">
                      轨道 B · Anima / SDXL Danbooru Style Tags (`style_tags_danbooru`)
                    </span>
                    <button
                      type="button"
                      onClick={() => void copyText('dan', draft.style_tags_danbooru)}
                      className="text-[10.5px] text-studio-muted hover:text-studio-text flex items-center gap-1"
                    >
                      {copiedKey === 'dan' ? <Check className="w-3 h-3 text-emerald-500" /> : <ClipboardCopy className="w-3 h-3" />}
                      <span>{copiedKey === 'dan' ? '已复制' : '复制'}</span>
                    </button>
                  </div>
                  <textarea
                    rows={2}
                    data-testid="style-tpl-tags-danbooru"
                    readOnly={isReadonly}
                    value={draft.style_tags_danbooru}
                    onChange={(e) => patchDraft({ style_tags_danbooru: e.target.value })}
                    className="studio-input w-full p-2.5 text-[11.5px] font-mono leading-relaxed resize-y read-only:opacity-85"
                  />
                </div>

                {/* Track C */}
                <div className="space-y-1">
                  <div className="flex items-center justify-between text-[11px]">
                    <span className="font-semibold text-studio-secondary">
                      轨道 C · 定向防漂移负向提示词 (`style_negative_prompt`)
                    </span>
                    <button
                      type="button"
                      onClick={() => void copyText('neg', draft.style_negative_prompt)}
                      className="text-[10.5px] text-studio-muted hover:text-studio-text flex items-center gap-1"
                    >
                      {copiedKey === 'neg' ? <Check className="w-3 h-3 text-emerald-500" /> : <ClipboardCopy className="w-3 h-3" />}
                      <span>{copiedKey === 'neg' ? '已复制' : '复制'}</span>
                    </button>
                  </div>
                  <textarea
                    rows={2}
                    data-testid="style-tpl-negative-prompt"
                    readOnly={isReadonly}
                    value={draft.style_negative_prompt}
                    onChange={(e) => patchDraft({ style_negative_prompt: e.target.value })}
                    className="studio-input w-full p-2.5 text-[11.5px] font-mono leading-relaxed resize-y read-only:opacity-85"
                  />
                </div>
              </div>

              {/* Typography & Lettering Fonts */}
              <div className="rounded-xl bg-studio-surface/75 border border-studio-border p-3.5 space-y-2.5">
                <div className="text-xs font-semibold text-studio-text">默认配套免费商用字体套件</div>
                <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5 text-xs">
                  <div>
                    <label className="text-[10.5px] text-studio-muted block mb-1">对白气泡字体</label>
                    <select
                      disabled={isReadonly}
                      value={draft.speech_font}
                      onChange={(e) => patchDraft({ speech_font: e.target.value })}
                      className="studio-select w-full h-8 px-2 text-xs disabled:opacity-75"
                    >
                      {FONT_OPTIONS.map((f) => (
                        <option key={f.id} value={f.id}>
                          {f.label}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label className="text-[10.5px] text-studio-muted block mb-1">旁白框字体</label>
                    <select
                      disabled={isReadonly}
                      value={draft.narration_font}
                      onChange={(e) => patchDraft({ narration_font: e.target.value })}
                      className="studio-select w-full h-8 px-2 text-xs disabled:opacity-75"
                    >
                      {FONT_OPTIONS.map((f) => (
                        <option key={f.id} value={f.id}>
                          {f.label}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label className="text-[10.5px] text-studio-muted block mb-1">拟声词 / 标题字体</label>
                    <select
                      disabled={isReadonly}
                      value={draft.sfx_font}
                      onChange={(e) => patchDraft({ sfx_font: e.target.value })}
                      className="studio-select w-full h-8 px-2 text-xs disabled:opacity-75"
                    >
                      {FONT_OPTIONS.map((f) => (
                        <option key={f.id} value={f.id}>
                          {f.label}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>
              </div>
            </div>
          </>
        )}
      </section>
    </div>
  );
};
