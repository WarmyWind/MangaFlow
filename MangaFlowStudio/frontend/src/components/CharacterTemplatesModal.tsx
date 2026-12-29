import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  BookMarked,
  Check,
  Image as ImageIcon,
  Layers,
  Loader2,
  Maximize2,
  Palette,
  Plus,
  RefreshCw,
  Save,
  Search,
  Sparkles,
  Star,
  Tag,
  Trash2,
  Upload,
  UserPlus,
  Users,
  Wand2,
  X,
} from 'lucide-react';
import { studioApi } from '../api/client';
import { DriftLintBadge } from './DriftLintBadge';
import { LiquidTabs } from './LiquidTabs';
import { StyleTemplatesPanel } from './StyleTemplatesPanel';
import { autoCleanCharacterDriftLocal, lintCharacterDriftLocal } from '../utils/driftLinter';
import { ANIMA_DEFAULTS, MOSS_IMAGE_DEFAULTS } from '../utils/formatters';
import type {
  BackendCapabilities,
  CharacterTemplate,
  CharacterTemplateGenerationParams,
  CharacterTemplateImage,
  CharacterTemplateImageKind,
  CharacterTemplateTagCount,
  ComfyArchitecture,
  LoraBinding,
  ProjectDetail,
  ProviderId,
  StyleTemplate,
} from '../types/studio';

interface CharacterTemplatesModalProps {
  open: boolean;
  initialTab?: 'characters' | 'styles';
  initialTemplateId?: string | null;
  initialStyleTemplateId?: string | null;
  initialStyleAction?: 'browse' | 'create' | 'save_from_project';
  activeProject: ProjectDetail | null;
  backends: BackendCapabilities | null;
  onClose: () => void;
  onApplied: (projectId: string, characterId: string) => Promise<void> | void;
  onStyleTemplateApplied?: (projectId: string, tpl: StyleTemplate) => Promise<void> | void;
  onStyleTemplatesChanged?: (templates: StyleTemplate[]) => void;
  onOpenLoraHub?: (ctx?: { architecture?: string; search?: string }) => void;
  onToast: (msg: string, kind?: 'info' | 'success' | 'error') => void;
}

const IMAGE_KIND_OPTIONS: { id: CharacterTemplateImageKind; label: string; badgeClass: string }[] = [
  { id: 'turnaround', label: '三视图', badgeClass: 'studio-badge-indigo' },
  { id: 'costume', label: '服装参考', badgeClass: 'studio-badge-emerald' },
  { id: 'expression', label: '表情特写', badgeClass: 'studio-badge-pink' },
  { id: 'state_variant', label: '状态变体', badgeClass: 'studio-badge-amber' },
  { id: 'other', label: '其他参考', badgeClass: 'studio-badge-neutral' },
];

const KIND_META_MAP: Record<string, { label: string; badgeClass: string }> = Object.fromEntries(
  IMAGE_KIND_OPTIONS.map((o) => [o.id, { label: o.label, badgeClass: o.badgeClass }]),
);

function archShortLabel(gp?: CharacterTemplateGenerationParams): string {
  if (!gp) return 'ComfyUI';
  if (gp.provider === 'external_api') return gp.api_type === 'openai_compat' ? 'OpenAI API' : 'Nano Banana';
  const a = String(gp.architecture || '').toLowerCase();
  if (a === 'moss_image') return 'MOSS-Image';
  if (a === 'anima') return 'Anima';
  if (a === 'sdxl') return 'SDXL';
  if (a === 'flux') return 'Flux';
  return a || 'ComfyUI';
}

interface DraftState {
  name: string;
  tags: string[];
  role_summary: string;
  gender_tag: string;
  age_appearance: string;
  slots: {
    head: string;
    upper: string;
    lower: string;
    signature_anchor: string;
    canonical_palette: string;
    monochrome_translation: string;
  };
  consistency_notes: string;
  state_variants: { key: string; value: string }[];
  generation_params: CharacterTemplateGenerationParams;
  lora_name: string;
  lora_strength: number;
  lora_trigger: string;
}

function templateToDraft(tpl: CharacterTemplate): DraftState {
  return {
    name: tpl.name || '',
    tags: [...(tpl.tags || [])],
    role_summary: tpl.role_summary || '',
    gender_tag: tpl.gender_tag || '1girl',
    age_appearance: tpl.age_appearance || '',
    slots: {
      head: tpl.slots?.head || '',
      upper: tpl.slots?.upper || '',
      lower: tpl.slots?.lower || '',
      signature_anchor: tpl.slots?.signature_anchor || '',
      canonical_palette: tpl.slots?.canonical_palette || '',
      monochrome_translation: tpl.slots?.monochrome_translation || '',
    },
    consistency_notes: tpl.consistency_notes || '',
    state_variants: Object.entries(tpl.state_variants || {}).map(([key, value]) => ({ key, value })),
    generation_params: {
      ...tpl.generation_params,
      loras: (tpl.generation_params?.loras || []).map((l) => ({ ...l })),
    },
    lora_name: tpl.lora_name || '',
    lora_strength: tpl.lora_strength ?? 0.75,
    lora_trigger: tpl.lora_trigger || '',
  };
}

function parseTagsText(raw: string): string[] {
  return raw
    .split(/[,，;；\n]+/)
    .map((x) => x.trim())
    .filter(Boolean);
}

function mergeTagsUnique(base: string[], extra: string[]): string[] {
  const out: string[] = [];
  const seen = new Set<string>();
  for (const t of [...base, ...extra]) {
    const clean = t.trim();
    if (!clean) continue;
    const key = clean.toLowerCase();
    if (!seen.has(key)) {
      seen.add(key);
      out.push(clean);
    }
  }
  return out;
}

function buildPatchFromDraft(draft: DraftState, pendingTagInput = ''): Record<string, unknown> {
  const svObj: Record<string, string> = {};
  for (const row of draft.state_variants) {
    const k = row.key.trim();
    if (k) svObj[k] = row.value.trim();
  }
  const mergedTags = pendingTagInput.trim()
    ? mergeTagsUnique(draft.tags, parseTagsText(pendingTagInput))
    : draft.tags;
  return {
    name: draft.name.trim() || '未命名人设模板',
    tags: mergedTags,
    role_summary: draft.role_summary,
    gender_tag: draft.gender_tag,
    age_appearance: draft.age_appearance,
    slots: draft.slots,
    consistency_notes: draft.consistency_notes,
    state_variants: svObj,
    generation_params: draft.generation_params,
    lora_name: draft.lora_name.trim(),
    lora_strength: draft.lora_strength,
    lora_trigger: draft.lora_trigger.trim(),
  };
}

export const CharacterTemplatesModal: React.FC<CharacterTemplatesModalProps> = ({
  open,
  initialTab = 'characters',
  initialTemplateId,
  initialStyleTemplateId = null,
  initialStyleAction = 'browse',
  activeProject,
  backends,
  onClose,
  onApplied,
  onStyleTemplateApplied,
  onStyleTemplatesChanged,
  onOpenLoraHub,
  onToast,
}) => {
  const [activeLibTab, setActiveLibTab] = useState<'characters' | 'styles'>(initialTab);
  const [templates, setTemplates] = useState<CharacterTemplate[]>([]);
  const [allTagCounts, setAllTagCounts] = useState<CharacterTemplateTagCount[]>([]);
  const [matchedCount, setMatchedCount] = useState(0);
  const [totalCount, setTotalCount] = useState(0);
  const [loading, setLoading] = useState(false);
  const [searchQuery, setSearchQuery] = useState('');
  const [selectedTags, setSelectedTags] = useState<string[]>([]);
  const [tagMode, setTagMode] = useState<'all' | 'any'>('all');
  const [tagDraftInput, setTagDraftInput] = useState('');
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [draft, setDraft] = useState<DraftState | null>(null);
  const [dirty, setDirty] = useState(false);

  const searchDebounceRef = useRef<number | null>(null);
  const loadSeqRef = useRef(0);

  // Action states
  const [busyKey, setBusyKey] = useState('');
  const [applyMode, setApplyMode] = useState<'add' | 'overwrite'>('add');
  const [targetCharId, setTargetCharId] = useState('');
  const [applyGenParams, setApplyGenParams] = useState(false);

  // Upload controls
  const [uploadKind, setUploadKind] = useState<CharacterTemplateImageKind>('costume');
  const [uploadLabel, setUploadLabel] = useState('');
  const [uploadSetPrimary, setUploadSetPrimary] = useState(false);
  const uploadInputRef = useRef<HTMLInputElement>(null);

  // LoRA picker quick-add
  const [loraToAdd, setLoraToAdd] = useState('');

  // Live Regeneration controls
  const [regenKind, setRegenKind] = useState<CharacterTemplateImageKind>('turnaround');
  const [regenLabel, setRegenLabel] = useState('');
  const [regenInstruction, setRegenInstruction] = useState('');
  const [regenUseCharRef, setRegenUseCharRef] = useState(false);
  const [regenSetPrimary, setRegenSetPrimary] = useState(false);

  // Lightbox preview
  const [lightboxImg, setLightboxImg] = useState<CharacterTemplateImage | null>(null);

  // Escape closes lightbox FIRST without dismissing CharacterTemplatesModal!
  useEffect(() => {
    if (!lightboxImg) return;
    const onKeyCapture = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        e.stopPropagation();
        setLightboxImg(null);
      }
    };
    window.addEventListener('keydown', onKeyCapture, true);
    return () => window.removeEventListener('keydown', onKeyCapture, true);
  }, [lightboxImg]);

  const selectedTemplate = useMemo(
    () => templates.find((t) => t.id === selectedId) || null,
    [templates, selectedId],
  );

  const loadTemplates = useCallback(
    async (opts?: {
      selectId?: string | null;
      q?: string;
      tags?: string[];
      mode?: 'all' | 'any';
    }) => {
      const seq = ++loadSeqRef.current;
      setLoading(true);
      try {
        const useQ = opts?.q !== undefined ? opts.q : searchQuery;
        const useTags = opts?.tags !== undefined ? opts.tags : selectedTags;
        const useMode = opts?.mode !== undefined ? opts.mode : tagMode;
        const res = await studioApi.listCharacterTemplates({
          q: useQ.trim() || undefined,
          tags: useTags.length > 0 ? useTags : undefined,
          tag_mode: useTags.length > 1 ? useMode : 'all',
        });
        if (seq !== loadSeqRef.current) return;
        const list = res.templates || [];
        setTemplates(list);
        setAllTagCounts(res.all_tags || []);
        setMatchedCount(res.matched_count ?? list.length);
        setTotalCount(res.total_count ?? list.length);

        const preferredId = opts?.selectId !== undefined ? opts.selectId : selectedId;
        const found = preferredId ? list.find((t) => t.id === preferredId) : null;
        if (found) {
          setSelectedId(found.id);
          setDraft(templateToDraft(found));
          setTagDraftInput('');
          setDirty(false);
        } else if (list.length > 0) {
          setSelectedId(list[0].id);
          setDraft(templateToDraft(list[0]));
          setTagDraftInput('');
          setDirty(false);
        } else {
          setSelectedId(null);
          setDraft(null);
          setTagDraftInput('');
          setDirty(false);
        }
      } catch (e) {
        if (seq === loadSeqRef.current) {
          onToast(`加载人设模板库失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
        }
      } finally {
        if (seq === loadSeqRef.current) {
          setLoading(false);
        }
      }
    },
    [onToast, searchQuery, selectedId, selectedTags, tagMode],
  );

  useEffect(() => {
    if (!open) return;
    setActiveLibTab(initialTab);
    setLightboxImg(null);
    setApplyMode('add');
    setTargetCharId(activeProject?.characters?.[0]?.id || '');
    setSearchQuery('');
    setSelectedTags([]);
    setTagMode('all');
    setTagDraftInput('');
    void loadTemplates({ selectId: initialTemplateId || undefined, q: '', tags: [], mode: 'all' });
  }, [open, initialTab, initialTemplateId]);

  useEffect(() => {
    const chars = activeProject?.characters || [];
    if (chars.length === 0) {
      setApplyMode('add');
      setTargetCharId('');
    } else if (!chars.some((c) => c.id === targetCharId)) {
      setTargetCharId(chars[0].id);
    }
  }, [activeProject, targetCharId]);

  useEffect(() => {
    return () => {
      if (searchDebounceRef.current) window.clearTimeout(searchDebounceRef.current);
    };
  }, []);

  const triggerDebouncedSearch = (nextQ: string, nextTags = selectedTags, nextMode = tagMode) => {
    if (searchDebounceRef.current) window.clearTimeout(searchDebounceRef.current);
    searchDebounceRef.current = window.setTimeout(() => {
      void loadTemplates({ q: nextQ, tags: nextTags, mode: nextMode });
    }, 180);
  };

  const handleToggleFilterTag = (tagStr: string) => {
    const low = tagStr.trim().toLowerCase();
    const exists = selectedTags.some((t) => t.toLowerCase() === low);
    const nextTags = exists
      ? selectedTags.filter((t) => t.toLowerCase() !== low)
      : [...selectedTags, tagStr.trim()];
    setSelectedTags(nextTags);
    void loadTemplates({ q: searchQuery, tags: nextTags, mode: tagMode });
  };

  const handleResetFilters = () => {
    if (searchDebounceRef.current) window.clearTimeout(searchDebounceRef.current);
    setSearchQuery('');
    setSelectedTags([]);
    setTagMode('all');
    void loadTemplates({ q: '', tags: [], mode: 'all' });
  };

  const handleSelectTemplate = (tpl: CharacterTemplate) => {
    setSelectedId(tpl.id);
    setDraft(templateToDraft(tpl));
    setTagDraftInput('');
    setDirty(false);
  };

  const patchDraft = (updater: (prev: DraftState) => DraftState) => {
    setDraft((prev) => {
      if (!prev) return prev;
      return updater(prev);
    });
    setDirty(true);
  };

  const patchGenParams = (patch: Partial<CharacterTemplateGenerationParams>) => {
    patchDraft((prev) => ({
      ...prev,
      generation_params: { ...prev.generation_params, ...patch },
    }));
  };

  const handleCreateBlank = async () => {
    setBusyKey('create_blank');
    try {
      const created = await studioApi.createCharacterTemplate({
        name: `新人设模板 ${templates.length + 1}`,
        tags: ['原创角色'],
        gender_tag: '1girl',
        generation_params: {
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
          width: 1264,
          height: 848,
        },
      });
      setTemplates((prev) => [created, ...prev]);
      setSelectedId(created.id);
      setDraft(templateToDraft(created));
      setTagDraftInput('');
      setDirty(false);
      // Sync global tag counts cleanly
      void studioApi.listCharacterTemplates({
        q: searchQuery.trim() || undefined,
        tags: selectedTags.length > 0 ? selectedTags : undefined,
        tag_mode: selectedTags.length > 1 ? tagMode : 'all',
      }).then((res) => {
        setAllTagCounts(res.all_tags || []);
        setTotalCount(res.total_count ?? res.templates.length);
        setMatchedCount(res.matched_count ?? res.templates.length);
      }).catch(() => {});
      onToast(`已新建空白人设模板「${created.name}」`, 'success');
    } catch (e) {
      onToast(`新建模板失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
    } finally {
      setBusyKey('');
    }
  };

  const handleDeleteTemplate = async (tpl: CharacterTemplate, e: React.MouseEvent) => {
    e.stopPropagation();
    setBusyKey(`del:${tpl.id}`);
    try {
      await studioApi.deleteCharacterTemplate(tpl.id);
      const remaining = templates.filter((t) => t.id !== tpl.id);
      setTemplates(remaining);
      if (selectedId === tpl.id) {
        if (remaining.length > 0) {
          setSelectedId(remaining[0].id);
          setDraft(templateToDraft(remaining[0]));
        } else {
          setSelectedId(null);
          setDraft(null);
        }
        setTagDraftInput('');
        setDirty(false);
      }
      void studioApi
        .listCharacterTemplates({
          q: searchQuery.trim() || undefined,
          tags: selectedTags.length > 0 ? selectedTags : undefined,
          tag_mode: selectedTags.length > 1 ? tagMode : 'all',
        })
        .then((res) => {
          setAllTagCounts(res.all_tags || []);
          setTotalCount(res.total_count ?? res.templates.length);
          setMatchedCount(res.matched_count ?? res.templates.length);
        })
        .catch(() => {});
      onToast(`已删除人设模板「${tpl.name}」`, 'info');
    } catch (err) {
      onToast(`删除模板失败: ${err instanceof Error ? err.message : String(err)}`, 'error');
    } finally {
      setBusyKey('');
    }
  };

  const handleSave = async (): Promise<CharacterTemplate | null> => {
    if (!selectedId || !draft) return null;
    setBusyKey('save');
    try {
      const updated = await studioApi.updateCharacterTemplate(
        selectedId,
        buildPatchFromDraft(draft, tagDraftInput),
      );
      setTemplates((prev) => prev.map((t) => (t.id === updated.id ? updated : t)));
      setDraft(templateToDraft(updated));
      setTagDraftInput('');
      setDirty(false);
      // Refresh authoritative tag counts
      void studioApi
        .listCharacterTemplates({
          q: searchQuery.trim() || undefined,
          tags: selectedTags.length > 0 ? selectedTags : undefined,
          tag_mode: selectedTags.length > 1 ? tagMode : 'all',
        })
        .then((res) => {
          setAllTagCounts(res.all_tags || []);
          setTotalCount(res.total_count ?? res.templates.length);
          setMatchedCount(res.matched_count ?? res.templates.length);
        })
        .catch(() => {});
      onToast(`已保存人设模板「${updated.name}」`, 'success');
      return updated;
    } catch (e) {
      onToast(`保存失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
      return null;
    } finally {
      setBusyKey('');
    }
  };

  const handleUploadImage = async (file: File | null) => {
    if (!file || !selectedId) return;
    setBusyKey('upload');
    try {
      const res = await studioApi.uploadCharacterTemplateImage(selectedId, file, {
        kind: uploadKind,
        label: uploadLabel.trim() || undefined,
        set_primary: uploadSetPrimary,
      });
      setTemplates((prev) => prev.map((t) => (t.id === res.template.id ? res.template : t)));
      setUploadLabel('');
      setUploadSetPrimary(false);
      onToast(`已添加参考图「${res.image.label}」`, 'success');
    } catch (e) {
      onToast(`上传参考图失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
    } finally {
      setBusyKey('');
      if (uploadInputRef.current) uploadInputRef.current.value = '';
    }
  };

  const handleSetPrimaryImage = async (imgId: string) => {
    if (!selectedId) return;
    setBusyKey(`prim:${imgId}`);
    try {
      const updated = await studioApi.setPrimaryCharacterTemplateImage(selectedId, imgId);
      setTemplates((prev) => prev.map((t) => (t.id === updated.id ? updated : t)));
      onToast('已更新主参考图', 'success');
    } catch (e) {
      onToast(`设置主图失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
    } finally {
      setBusyKey('');
    }
  };

  const handleDeleteImage = async (imgId: string) => {
    if (!selectedId) return;
    setBusyKey(`delimg:${imgId}`);
    try {
      const updated = await studioApi.deleteCharacterTemplateImage(selectedId, imgId);
      setTemplates((prev) => prev.map((t) => (t.id === updated.id ? updated : t)));
      if (lightboxImg?.id === imgId) setLightboxImg(null);
      onToast('已移除该参考图', 'info');
    } catch (e) {
      onToast(`删除参考图失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
    } finally {
      setBusyKey('');
    }
  };

  const handleCompilePrompt = async () => {
    if (!selectedId || !draft) return;
    setBusyKey('compile');
    try {
      const compiled = await studioApi.compileCharacterTemplatePrompt(selectedId, {
        name: draft.name,
        gender_tag: draft.gender_tag,
        age_appearance: draft.age_appearance,
        slots: draft.slots,
        consistency_notes: draft.consistency_notes,
        lora_trigger: draft.lora_trigger,
        image_kind: regenKind,
        custom_instruction: regenInstruction.trim(),
      });
      patchGenParams({
        prompt_natural: compiled.prompt_natural,
        negative_prompt: compiled.negative_prompt,
        width: compiled.recommended_width,
        height: compiled.recommended_height,
      });
      onToast('已由人设细节与一致性文本自动编译提示词', 'success');
    } catch (e) {
      onToast(`编译提示词失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
    } finally {
      setBusyKey('');
    }
  };

  const handleRegenerate = async () => {
    if (!selectedId || !draft) return;
    if (draft.generation_params.provider === 'comfyui' && backends && !backends.comfyui.online) {
      onToast('ComfyUI 当前未连接：请先启动本地 ComfyUI，或切换到「外部生图 API」后再重新生图。', 'error');
      return;
    }
    setBusyKey('regen');
    try {
      const patch = buildPatchFromDraft(draft, tagDraftInput);
      const res = await studioApi.regenerateCharacterTemplate(selectedId, {
        ...patch,
        image_kind: regenKind,
        label: regenLabel.trim() || undefined,
        custom_instruction: regenInstruction.trim(),
        use_primary_as_charref: regenUseCharRef,
        set_primary: regenSetPrimary,
      });
      setTemplates((prev) => prev.map((t) => (t.id === res.template.id ? res.template : t)));
      setDraft(templateToDraft(res.template));
      setTagDraftInput('');
      setDirty(false);
      setRegenLabel('');
      onToast(
        `新参考图「${res.image.label}」生成完成 (seed=${res.seed}${res.used_primary_as_charref ? ' · 已锁定主图同脸' : ''})`,
        'success',
      );
    } catch (e) {
      onToast(`重新生图失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
    } finally {
      setBusyKey('');
    }
  };

  const handleApplyToProject = async () => {
    if (!selectedId || !activeProject || !draft) {
      onToast('请先打开一个目标漫画项目再复用模板', 'info');
      return;
    }
    setBusyKey('apply');
    try {
      // Save unsaved edits first so target project always receives latest edits!
      if (dirty || tagDraftInput.trim()) {
        await studioApi.updateCharacterTemplate(selectedId, buildPatchFromDraft(draft, tagDraftInput));
        setTagDraftInput('');
        setDirty(false);
      }
      const res = await studioApi.applyCharacterTemplate(selectedId, {
        project_id: activeProject.id,
        mode: applyMode,
        target_character_id: applyMode === 'overwrite' ? targetCharId : undefined,
        apply_generation_params: applyGenParams,
      });
      await onApplied(activeProject.id, res.character_id);
      onToast(
        `已将人设模板「${draft.name}」复用到项目「${activeProject.title}」(${applyMode === 'overwrite' ? '已覆盖角色' : '已新增角色'} ${res.character_id}${applyGenParams ? ' · 并同步生图参数' : ''})`,
        'success',
      );
    } catch (e) {
      onToast(`复用失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
    } finally {
      setBusyKey('');
    }
  };

  const handleSwitchArchitecture = (nextArch: ComfyArchitecture) => {
    if (nextArch === 'moss_image') {
      patchGenParams({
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
      patchGenParams({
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
      patchGenParams({ architecture: nextArch, flow_shift: null });
    }
  };

  const handleAddLora = (nameToAdd: string) => {
    const clean = nameToAdd.trim();
    if (!clean || !draft) return;
    const existing = draft.generation_params.loras || [];
    if (existing.some((l) => l.name.toLowerCase() === clean.toLowerCase())) {
      onToast('该 LoRA 已在列表中', 'info');
      return;
    }
    const next: LoraBinding[] = [...existing, { name: clean, strength: 0.7, enabled: true }];
    patchGenParams({ loras: next });
    setLoraToAdd('');
  };

  if (!open) return null;

  const comfyModels = backends?.comfyui.models || [MOSS_IMAGE_DEFAULTS.model, ANIMA_DEFAULTS.model];
  const comfyLoras = backends?.comfyui.loras || [];
  const samplers = backends?.comfyui.samplers || ['euler', 'er_sde', 'euler_ancestral', 'dpmpp_2m'];
  const schedulers = backends?.comfyui.schedulers || ['simple', 'normal', 'karras', 'sgm_uniform'];

  return (
    <div
      data-testid="character-templates-modal"
      className="fixed inset-0 z-50 bg-black/65 backdrop-blur-sm flex items-center justify-center p-3 sm:p-5"
      onClick={onClose}
    >
      <div
        className="w-full max-w-6xl h-[88vh] rounded-2xl bg-studio-panel border border-studio-borderStrong shadow-float flex flex-col overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Top Modal Header */}
        <div className="h-14 min-h-[56px] px-5 border-b border-studio-border flex items-center justify-between gap-3 shrink-0">
          <div className="flex items-center gap-2.5 min-w-0">
            <div className="w-8 h-8 rounded-lg studio-badge-indigo flex items-center justify-center shrink-0">
              {activeLibTab === 'styles' ? <Palette className="w-4 h-4" /> : <BookMarked className="w-4 h-4" />}
            </div>
            <div className="min-w-0">
              <h2 className="text-sm font-semibold text-studio-text truncate">
                {activeLibTab === 'styles'
                  ? '全局模板库 · 画风模板 (Style Templates)'
                  : '全局模板库 · 人设模板 (Character Templates)'}
              </h2>
              <p className="text-[11px] text-studio-muted truncate hidden md:block">
                {activeLibTab === 'styles'
                  ? '12 大主流商业漫风 + 自定义配方 · 本地模型/LoRA + 可下载扩展 + 三轨提示词一键套用'
                  : '全局独立存储 · 保存多张参考图（三视图/服装/表情）、一致性文本与绑定模型/LoRA，跨项目一键复用'}
              </p>
            </div>
          </div>

          <LiquidTabs<'characters' | 'styles'>
            value={activeLibTab}
            onChange={setActiveLibTab}
            className="rounded-xl p-1 shrink-0"
            buttonClassName="h-8 px-3 rounded-lg text-xs font-semibold gap-1.5"
            options={[
              {
                id: 'characters',
                testId: 'template-lib-tab-characters',
                icon: <Users className="w-3.5 h-3.5" />,
                label: '人设模板',
                pillClassName: 'bg-indigo-600 shadow-sm shadow-indigo-500/30',
              },
              {
                id: 'styles',
                testId: 'template-lib-tab-styles',
                icon: <Palette className="w-3.5 h-3.5" />,
                label: '画风模板',
                pillClassName: 'bg-violet-600 shadow-sm shadow-violet-500/30',
              },
            ]}
          />

          <div className="flex items-center gap-2 shrink-0">
            {activeLibTab === 'characters' && (
              <button
                type="button"
                onClick={() => void loadTemplates()}
                title="刷新人设模板库"
                className="h-8 px-2.5 rounded-lg bg-studio-surface hover:bg-studio-hover border border-studio-border text-xs text-studio-secondary hover:text-studio-text flex items-center gap-1"
              >
                <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
                <span className="hidden sm:inline">刷新</span>
              </button>
            )}
            <button
              type="button"
              data-testid="char-tpl-close-btn"
              onClick={onClose}
              className="w-8 h-8 rounded-lg hover:bg-studio-surface flex items-center justify-center text-studio-muted hover:text-studio-text"
              title="关闭 (ESC)"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>

        {/* Tabbed Body: Style Templates vs Character Templates */}
        {activeLibTab === 'styles' ? (
          <StyleTemplatesPanel
            open={open && activeLibTab === 'styles'}
            initialTemplateId={initialStyleTemplateId}
            initialAction={initialStyleAction}
            activeProject={activeProject}
            backends={backends}
            onTemplatesChanged={onStyleTemplatesChanged}
            onApplied={onStyleTemplateApplied}
            onOpenLoraHub={onOpenLoraHub}
            onToast={onToast}
          />
        ) : (
        <div className="flex-1 min-h-0 flex flex-col lg:flex-row overflow-hidden">
          {/* LEFT PANE: Template Gallery */}
          <aside className="w-full lg:w-[320px] xl:w-[340px] shrink-0 border-b lg:border-b-0 lg:border-r border-studio-border bg-studio-app/40 flex flex-col min-h-[200px] lg:min-h-0 max-h-[34vh] lg:max-h-none">
            <div className="p-3 border-b border-studio-border space-y-2.5 shrink-0">
              <div className="flex items-center gap-1.5">
                <div className="relative flex-1">
                  <Search className="w-3.5 h-3.5 text-studio-muted absolute left-2.5 top-1/2 -translate-y-1/2" />
                  <input
                    type="text"
                    data-testid="char-tpl-search-input"
                    value={searchQuery}
                    onChange={(e) => {
                      const nextQ = e.target.value;
                      setSearchQuery(nextQ);
                      triggerDebouncedSearch(nextQ);
                    }}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter') {
                        if (searchDebounceRef.current) window.clearTimeout(searchDebounceRef.current);
                        void loadTemplates({ q: searchQuery, tags: selectedTags, mode: tagMode });
                      }
                    }}
                    placeholder="搜人设名、服饰、一致性、模型/LoRA（空格多词）…"
                    className="studio-input w-full h-8 pl-8 pr-7 text-xs"
                  />
                  {searchQuery && (
                    <button
                      type="button"
                      data-testid="char-tpl-search-clear"
                      onClick={() => {
                        if (searchDebounceRef.current) window.clearTimeout(searchDebounceRef.current);
                        setSearchQuery('');
                        void loadTemplates({ q: '', tags: selectedTags, mode: tagMode });
                      }}
                      title="清空关键词"
                      className="absolute right-1.5 top-1/2 -translate-y-1/2 w-5 h-5 rounded hover:bg-studio-hover flex items-center justify-center text-studio-muted hover:text-studio-text"
                    >
                      <X className="w-3 h-3" />
                    </button>
                  )}
                </div>
                <button
                  type="button"
                  data-testid="char-tpl-create-blank-btn"
                  disabled={Boolean(busyKey)}
                  onClick={() => void handleCreateBlank()}
                  className="h-8 px-2.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-medium flex items-center gap-1 shrink-0 shadow-sm disabled:opacity-50"
                >
                  {busyKey === 'create_blank' ? (
                    <Loader2 className="w-3.5 h-3.5 animate-spin" />
                  ) : (
                    <Plus className="w-3.5 h-3.5" />
                  )}
                  <span>新建</span>
                </button>
              </div>

              {/* Filter Summary & Multi-Tag Mode / Reset Bar */}
              {(searchQuery.trim() || selectedTags.length > 0) && (
                <div className="flex items-center justify-between gap-2 text-[10.5px]">
                  <span data-testid="char-tpl-match-count" className="text-studio-secondary font-medium">
                    匹配 <span className="font-mono studio-accent-text">{matchedCount}</span> / {totalCount} 个模板
                  </span>
                  <div className="flex items-center gap-1.5">
                    {selectedTags.length > 1 && (
                      <button
                        type="button"
                        data-testid="char-tpl-tag-mode-toggle"
                        onClick={() => {
                          const nextMode = tagMode === 'all' ? 'any' : 'all';
                          setTagMode(nextMode);
                          void loadTemplates({ q: searchQuery, tags: selectedTags, mode: nextMode });
                        }}
                        className="px-1.5 py-0.5 rounded bg-studio-surface hover:bg-studio-hover border border-studio-border text-[10px] text-studio-secondary hover:text-studio-text"
                        title="切换多标签组合匹配逻辑"
                      >
                        {tagMode === 'all' ? '全部匹配 (AND)' : '任一匹配 (OR)'}
                      </button>
                    )}
                    <button
                      type="button"
                      data-testid="char-tpl-reset-filters-btn"
                      onClick={handleResetFilters}
                      className="px-1.5 py-0.5 rounded studio-soft-amber-btn text-[10px] font-medium"
                    >
                      重置筛选
                    </button>
                  </div>
                </div>
              )}

              {/* Clickable Tag Filter Bar (with global counts, multi-select!) */}
              {allTagCounts.length > 0 && (
                <div
                  data-testid="char-tpl-tag-filter-bar"
                  className="flex items-center gap-1 flex-wrap max-h-20 overflow-y-auto studio-scroll"
                >
                  <button
                    type="button"
                    data-testid="char-tpl-tag-chip-all"
                    onClick={() => {
                      setSelectedTags([]);
                      void loadTemplates({ q: searchQuery, tags: [], mode: tagMode });
                    }}
                    className={`px-2 py-0.5 rounded-md text-[10.5px] font-medium transition ${
                      selectedTags.length === 0
                        ? 'studio-badge-indigo'
                        : 'bg-studio-surface hover:bg-studio-hover border border-studio-border text-studio-secondary'
                    }`}
                  >
                    全部 ({totalCount})
                  </button>
                  {allTagCounts.slice(0, 20).map((tc) => {
                    const isSelected = selectedTags.some((t) => t.toLowerCase() === tc.tag.toLowerCase());
                    return (
                      <button
                        key={tc.tag}
                        type="button"
                        data-testid={`char-tpl-tag-chip-${tc.tag}`}
                        onClick={() => handleToggleFilterTag(tc.tag)}
                        className={`px-2 py-0.5 rounded-md text-[10.5px] font-medium transition flex items-center gap-1 ${
                          isSelected
                            ? 'bg-indigo-600 text-white border border-indigo-500 shadow-sm'
                            : 'bg-studio-surface hover:bg-studio-hover border border-studio-border text-studio-secondary hover:text-studio-text'
                        }`}
                      >
                        <span>#{tc.tag}</span>
                        <span className={`text-[9.5px] font-mono ${isSelected ? 'opacity-90' : 'text-studio-muted'}`}>
                          {tc.count}
                        </span>
                      </button>
                    );
                  })}
                </div>
              )}
            </div>

            {/* Template Cards List */}
            <div className="flex-1 min-h-0 overflow-y-auto studio-scroll p-2.5 space-y-2">
              {loading && templates.length === 0 ? (
                <div className="py-12 flex items-center justify-center gap-2 text-xs text-studio-muted">
                  <Loader2 className="w-4 h-4 animate-spin studio-accent-text" />
                  <span>正在加载模板库…</span>
                </div>
              ) : templates.length === 0 ? (
                <div className="py-10 px-4 text-center space-y-2">
                  <BookMarked className="w-7 h-7 mx-auto text-studio-muted opacity-50" />
                  {searchQuery.trim() || selectedTags.length > 0 ? (
                    <>
                      <div className="text-xs font-medium text-studio-secondary">没有匹配当前筛选条件的人设模板</div>
                      <button
                        type="button"
                        onClick={handleResetFilters}
                        className="h-7 px-3 rounded-lg studio-soft-indigo-btn text-xs font-medium inline-flex items-center gap-1"
                      >
                        <span>重置关键词与标签筛选</span>
                      </button>
                    </>
                  ) : (
                    <>
                      <div className="text-xs font-medium text-studio-secondary">暂无人设模板</div>
                      <p className="text-[11px] text-studio-muted leading-relaxed">
                        点击上方「新建」，或在「分步流程 → 步骤 2 设定集」点击任意角色的「存为模板」一键归档。
                      </p>
                    </>
                  )}
                </div>
              ) : (
                templates.map((tpl) => {
                  const active = tpl.id === selectedId;
                  return (
                    <div
                      key={tpl.id}
                      data-testid={`char-tpl-card-${tpl.id}`}
                      onClick={() => handleSelectTemplate(tpl)}
                      className={`rounded-xl border p-2.5 cursor-pointer transition group ${
                        active
                          ? 'bg-studio-panel border-indigo-500/70 ring-1 ring-indigo-500/35 shadow-sm'
                          : 'bg-studio-panel/70 hover:bg-studio-panel border-studio-border'
                      }`}
                    >
                      {/* Uncropped 3:2 Thumbnail */}
                      <div className="aspect-[3/2] w-full rounded-lg border border-studio-border overflow-hidden bg-white flex items-center justify-center relative mb-2">
                        {tpl.primary_image_url ? (
                          <img
                            src={tpl.primary_image_url}
                            alt={tpl.name}
                            className="w-full h-full object-contain select-none"
                          />
                        ) : (
                          <div className="w-full h-full bg-studio-surface flex flex-col items-center justify-center gap-1 text-studio-muted">
                            <ImageIcon className="w-5 h-5 opacity-45" />
                            <span className="text-[10px]">暂无参考图</span>
                          </div>
                        )}
                        <span className="absolute top-1.5 left-1.5 px-1.5 py-0.5 rounded bg-black/65 text-white text-[10px] font-medium backdrop-blur-sm">
                          {tpl.images_count} 张参考图
                        </span>
                        <span className="absolute bottom-1.5 right-1.5 px-1.5 py-0.5 rounded bg-black/65 text-white text-[10px] font-mono backdrop-blur-sm">
                          {archShortLabel(tpl.generation_params)}
                        </span>
                      </div>

                      <div className="flex items-start justify-between gap-2">
                        <div className="min-w-0 flex-1">
                          <div className="flex items-center gap-1.5">
                            <span className="text-xs font-semibold text-studio-text truncate">{tpl.name}</span>
                            <DriftLintBadge
                              warnings={lintCharacterDriftLocal(tpl)}
                              characterId={tpl.id}
                              compact
                              showCleanBadge={false}
                            />
                          </div>
                          {tpl.generation_params?.model && (
                            <div className="text-[10px] font-mono text-studio-muted truncate mt-0.5">
                              {tpl.generation_params.model.replace(/\.(safetensors|ckpt|gguf)$/i, '')}
                            </div>
                          )}
                          {tpl.tags.length > 0 && (
                            <div className="flex items-center gap-1 flex-wrap mt-1.5">
                              {tpl.tags.slice(0, 5).map((tg) => {
                                const isSel = selectedTags.some((x) => x.toLowerCase() === tg.toLowerCase());
                                return (
                                  <button
                                    key={tg}
                                    type="button"
                                    onClick={(e) => {
                                      e.stopPropagation();
                                      handleToggleFilterTag(tg);
                                    }}
                                    title={`点击按标签 #${tg} 快速筛选同类人设`}
                                    className={`px-1.5 py-0.5 rounded text-[9.5px] transition ${
                                      isSel
                                        ? 'bg-indigo-600 text-white'
                                        : 'studio-badge-neutral hover:opacity-85'
                                    }`}
                                  >
                                    #{tg}
                                  </button>
                                );
                              })}
                            </div>
                          )}
                        </div>
                        <button
                          type="button"
                          data-testid={`char-tpl-delete-${tpl.id}`}
                          disabled={busyKey === `del:${tpl.id}`}
                          onClick={(e) => void handleDeleteTemplate(tpl, e)}
                          title="删除此模板"
                          className="w-7 h-7 rounded-lg hover:bg-studio-surface flex items-center justify-center text-studio-muted hover:text-rose-500 shrink-0 opacity-75 group-hover:opacity-100 transition"
                        >
                          {busyKey === `del:${tpl.id}` ? (
                            <Loader2 className="w-3.5 h-3.5 animate-spin" />
                          ) : (
                            <Trash2 className="w-3.5 h-3.5" />
                          )}
                        </button>
                      </div>
                    </div>
                  );
                })
              )}
            </div>
          </aside>

          {/* RIGHT PANE: Template Editor & Live Regeneration Studio */}
          <section className="flex-1 min-w-0 flex flex-col overflow-hidden bg-studio-panel">
            {!selectedTemplate || !draft ? (
              <div className="flex-1 flex flex-col items-center justify-center p-8 text-center space-y-3">
                <div className="w-12 h-12 rounded-2xl studio-badge-indigo flex items-center justify-center">
                  <BookMarked className="w-6 h-6" />
                </div>
                <div className="text-sm font-semibold text-studio-text">选择或新建一个人设模板</div>
                <p className="text-xs text-studio-muted max-w-md leading-relaxed">
                  每个模板可保存多张分类参考图（人物三视图、服装参考图、表情特写、状态变体）、详细一致性控制文本以及绑定的生图模型与 LoRA 权重。
                </p>
                <button
                  type="button"
                  onClick={() => void handleCreateBlank()}
                  className="h-9 px-4 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-semibold flex items-center gap-1.5 shadow-sm"
                >
                  <Plus className="w-4 h-4" />
                  <span>新建空白人设模板</span>
                </button>
              </div>
            ) : (
              <>
                {/* Sticky Top Action Bar: One-Click Apply + Save */}
                <div className="px-4 py-2.5 border-b border-studio-border bg-studio-surface/55 flex items-center justify-between gap-2 flex-wrap shrink-0">
                  <div className="flex items-center gap-2 flex-wrap">
                    <button
                      type="button"
                      data-testid="char-tpl-apply-btn"
                      disabled={!activeProject || Boolean(busyKey)}
                      onClick={() => void handleApplyToProject()}
                      title={
                        activeProject
                          ? `复用到当前项目「${activeProject.title}」`
                          : '请先打开一个漫画项目后再复用'
                      }
                      className="h-8 px-3 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-semibold flex items-center gap-1.5 shadow-sm disabled:opacity-45"
                    >
                      {busyKey === 'apply' ? (
                        <Loader2 className="w-3.5 h-3.5 animate-spin" />
                      ) : (
                        <UserPlus className="w-3.5 h-3.5" />
                      )}
                      <span>一键复用到当前项目</span>
                    </button>

                    <select
                      data-testid="char-tpl-apply-mode"
                      value={applyMode}
                      disabled={!activeProject}
                      onChange={(e) => setApplyMode(e.target.value as 'add' | 'overwrite')}
                      className="studio-select h-8 px-2 text-xs"
                    >
                      <option value="add">新增角色</option>
                      {(activeProject?.characters?.length || 0) > 0 && (
                        <option value="overwrite">覆盖现有角色</option>
                      )}
                    </select>

                    {applyMode === 'overwrite' && (activeProject?.characters?.length || 0) > 0 && (
                      <select
                        data-testid="char-tpl-overwrite-target"
                        value={targetCharId}
                        onChange={(e) => setTargetCharId(e.target.value)}
                        className="studio-select h-8 px-2 text-xs max-w-[160px]"
                      >
                        {activeProject!.characters.map((ch) => (
                          <option key={ch.id} value={ch.id}>
                            {ch.name} ({ch.id})
                          </option>
                        ))}
                      </select>
                    )}

                    <label className="flex items-center gap-1.5 text-[11.5px] text-studio-secondary cursor-pointer select-none pl-1">
                      <input
                        type="checkbox"
                        data-testid="char-tpl-apply-gen-params"
                        checked={applyGenParams}
                        onChange={(e) => setApplyGenParams(e.target.checked)}
                        className="accent-indigo-500"
                      />
                      <span>同时应用模型与 LoRA 参数</span>
                    </label>
                  </div>

                  <div className="flex items-center gap-2 shrink-0">
                    {dirty && (
                      <span className="text-[11px] studio-amber-text font-medium">未保存修改</span>
                    )}
                    <button
                      type="button"
                      data-testid="char-tpl-save-btn"
                      disabled={Boolean(busyKey)}
                      onClick={() => void handleSave()}
                      className="h-8 px-3.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-semibold flex items-center gap-1.5 shadow-sm disabled:opacity-50"
                    >
                      {busyKey === 'save' ? (
                        <Loader2 className="w-3.5 h-3.5 animate-spin" />
                      ) : (
                        <Save className="w-3.5 h-3.5" />
                      )}
                      <span>保存修改</span>
                    </button>
                  </div>
                </div>

                {/* Scrollable 3-Section Editor */}
                <div className="flex-1 min-h-0 overflow-y-auto studio-scroll p-4 space-y-5">
                  {/* SECTION A: Multi-Reference Image Gallery */}
                  <div className="rounded-xl bg-studio-surface/45 border border-studio-border p-3.5 space-y-3">
                    <div className="flex items-center justify-between gap-2 flex-wrap">
                      <h3 className="text-xs font-semibold text-studio-text flex items-center gap-1.5">
                        <ImageIcon className="w-3.5 h-3.5 studio-accent-text" />
                        <span>多参考图画廊（三视图 / 服装参考图 / 表情 / 状态变体）</span>
                        <span className="px-1.5 py-0.5 rounded studio-badge-neutral text-[10px] font-mono">
                          {selectedTemplate.reference_images.length} 张
                        </span>
                      </h3>
                    </div>

                    {/* Upload Bar */}
                    <div className="rounded-lg bg-studio-panel border border-studio-border p-2.5 flex items-center gap-2 flex-wrap">
                      <select
                        data-testid="char-tpl-upload-kind"
                        value={uploadKind}
                        onChange={(e) => setUploadKind(e.target.value as CharacterTemplateImageKind)}
                        className="studio-select h-8 px-2 text-xs"
                      >
                        {IMAGE_KIND_OPTIONS.map((o) => (
                          <option key={o.id} value={o.id}>
                            {o.label}
                          </option>
                        ))}
                      </select>
                      <input
                        type="text"
                        data-testid="char-tpl-upload-label"
                        value={uploadLabel}
                        onChange={(e) => setUploadLabel(e.target.value)}
                        placeholder="图片说明，例如：JK校服参考 / 日常连衣裙 / 主三视图…"
                        className="studio-input flex-1 min-w-[180px] h-8 px-2.5 text-xs"
                      />
                      <label className="flex items-center gap-1.5 text-[11px] text-studio-secondary cursor-pointer shrink-0">
                        <input
                          type="checkbox"
                          checked={uploadSetPrimary}
                          onChange={(e) => setUploadSetPrimary(e.target.checked)}
                          className="accent-indigo-500"
                        />
                        <span>设为主图</span>
                      </label>
                      <label className="h-8 px-3 rounded-lg studio-soft-indigo-btn text-xs font-medium flex items-center gap-1.5 cursor-pointer shrink-0">
                        {busyKey === 'upload' ? (
                          <Loader2 className="w-3.5 h-3.5 animate-spin" />
                        ) : (
                          <Upload className="w-3.5 h-3.5" />
                        )}
                        <span>+ 上传参考图</span>
                        <input
                          ref={uploadInputRef}
                          type="file"
                          data-testid="char-tpl-upload-input"
                          accept="image/*"
                          className="hidden"
                          onChange={(e) => void handleUploadImage(e.target.files?.[0] || null)}
                        />
                      </label>
                    </div>

                    {/* Reference Images Grid */}
                    {selectedTemplate.reference_images.length === 0 ? (
                      <div className="rounded-lg border border-dashed border-studio-borderStrong p-6 text-center text-xs text-studio-muted">
                        暂无参考图 — 可直接点击上方「+ 上传参考图」上传三视图或服装参考图，或在下方「一键微调重绘」直接生成。
                      </div>
                    ) : (
                      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-3 gap-3">
                        {selectedTemplate.reference_images.map((img) => {
                          const kmeta = KIND_META_MAP[img.kind] || KIND_META_MAP.other;
                          return (
                            <div
                              key={img.id}
                              data-testid={`char-tpl-img-${img.id}`}
                              className={`rounded-xl bg-studio-panel border overflow-hidden flex flex-col ${
                                img.is_primary
                                  ? 'border-amber-500/60 ring-1 ring-amber-500/25'
                                  : 'border-studio-border'
                              }`}
                            >
                              <div
                                className="aspect-[3/2] bg-white relative group cursor-zoom-in flex items-center justify-center overflow-hidden"
                                onClick={() => setLightboxImg(img)}
                                title="点击查看大图"
                              >
                                {img.url ? (
                                  <img
                                    src={img.url}
                                    alt={img.label}
                                    className="w-full h-full object-contain select-none"
                                  />
                                ) : (
                                  <ImageIcon className="w-6 h-6 text-slate-400" />
                                )}
                                <div className="absolute top-1.5 left-1.5 flex items-center gap-1">
                                  <span className={`px-1.5 py-0.5 rounded text-[10px] font-medium ${kmeta.badgeClass}`}>
                                    {kmeta.label}
                                  </span>
                                  {img.is_primary && (
                                    <span className="px-1.5 py-0.5 rounded studio-badge-amber text-[10px] font-semibold flex items-center gap-0.5">
                                      <Star className="w-2.5 h-2.5 fill-current" />
                                      主图
                                    </span>
                                  )}
                                </div>
                                <div className="absolute top-1.5 right-1.5 opacity-0 group-hover:opacity-100 transition px-1.5 py-0.5 rounded bg-black/65 text-white text-[10px] flex items-center gap-1 pointer-events-none">
                                  <Maximize2 className="w-2.5 h-2.5" />
                                  <span>大图</span>
                                </div>
                              </div>

                              <div className="px-2.5 py-2 flex items-center justify-between gap-2 border-t border-studio-border">
                                <div className="min-w-0">
                                  <div className="text-[11.5px] font-medium text-studio-text truncate">
                                    {img.label}
                                  </div>
                                  <div className="text-[10px] font-mono text-studio-muted">
                                    {img.width}×{img.height}
                                  </div>
                                </div>
                                <div className="flex items-center gap-1 shrink-0">
                                  {!img.is_primary && (
                                    <button
                                      type="button"
                                      data-testid={`char-tpl-set-primary-${img.id}`}
                                      disabled={Boolean(busyKey)}
                                      onClick={() => void handleSetPrimaryImage(img.id)}
                                      className="h-6 px-2 rounded bg-studio-surface hover:bg-studio-hover border border-studio-border text-[10.5px] text-studio-secondary hover:text-studio-text flex items-center gap-1"
                                      title="设为主参考图"
                                    >
                                      <Star className="w-3 h-3" />
                                      <span>设为主图</span>
                                    </button>
                                  )}
                                  <button
                                    type="button"
                                    data-testid={`char-tpl-del-img-${img.id}`}
                                    disabled={Boolean(busyKey)}
                                    onClick={() => void handleDeleteImage(img.id)}
                                    className="w-6 h-6 rounded hover:bg-studio-surface flex items-center justify-center text-studio-muted hover:text-rose-500"
                                    title="删除此参考图"
                                  >
                                    <Trash2 className="w-3 h-3" />
                                  </button>
                                </div>
                              </div>
                            </div>
                          );
                        })}
                      </div>
                    )}
                  </div>

                  {/* SECTION B: Character Details & Consistency Text */}
                  <div className="rounded-xl bg-studio-surface/45 border border-studio-border p-3.5 space-y-3">
                    <h3 className="text-xs font-semibold text-studio-text flex items-center gap-1.5">
                      <Tag className="w-3.5 h-3.5 studio-accent-text" />
                      <span>人设细节与一致性文本（直接用于控制生图与跨页一致性）</span>
                    </h3>

                    {/* Live Anti-Micro-Drift Linter Badge & 1-Click Optimizer */}
                    <DriftLintBadge
                      warnings={lintCharacterDriftLocal({
                        id: selectedTemplate.id,
                        name: draft.name,
                        slots: draft.slots,
                        consistency_notes: draft.consistency_notes,
                      })}
                      characterId={`tpl-${selectedTemplate.id}`}
                      busy={busyKey === 'drift-clean'}
                      onAutoOptimize={async () => {
                        setBusyKey('drift-clean');
                        try {
                          const res = await studioApi.driftLintCharacters({
                            character: {
                              id: selectedTemplate.id,
                              name: draft.name,
                              slots: draft.slots,
                              consistency_notes: draft.consistency_notes,
                            },
                            apply_clean: false,
                          });
                          const cleaned = res.cleaned_characters?.[0];
                          const local = autoCleanCharacterDriftLocal({
                            id: selectedTemplate.id,
                            name: draft.name,
                            slots: draft.slots,
                            consistency_notes: draft.consistency_notes,
                          });
                          patchDraft((p) => ({
                            ...p,
                            slots: cleaned?.slots ? { ...p.slots, ...cleaned.slots } : local.slots,
                            consistency_notes:
                              typeof (cleaned as unknown as { consistency_notes?: string })?.consistency_notes ===
                              'string'
                                ? (cleaned as unknown as { consistency_notes?: string }).consistency_notes!
                                : local.consistency_notes,
                          }));
                          onToast('已一键优化为抗漂移稳定设定！请点击右上角「保存修改」持久化。', 'success');
                        } catch {
                          const local = autoCleanCharacterDriftLocal({
                            id: selectedTemplate.id,
                            name: draft.name,
                            slots: draft.slots,
                            consistency_notes: draft.consistency_notes,
                          });
                          patchDraft((p) => ({
                            ...p,
                            slots: local.slots,
                            consistency_notes: local.consistency_notes,
                          }));
                          onToast('已一键优化为抗漂移稳定设定！请点击右上角「保存修改」持久化。', 'success');
                        } finally {
                          setBusyKey('');
                        }
                      }}
                    />

                    <div className="grid grid-cols-1 md:grid-cols-12 gap-2.5">
                      <div className="md:col-span-5">
                        <label className="text-[10.5px] text-studio-muted block mb-1">模板显示名称</label>
                        <input
                          type="text"
                          data-testid="char-tpl-name-input"
                          value={draft.name}
                          onChange={(e) => patchDraft((p) => ({ ...p, name: e.target.value }))}
                          placeholder="例如：爱尔莎（旧型号茉莉白）"
                          className="studio-input w-full h-8 px-2.5 text-xs font-semibold"
                        />
                      </div>
                      <div className="md:col-span-2">
                        <label className="text-[10.5px] text-studio-muted block mb-1">角色性别</label>
                        <select
                          value={draft.gender_tag}
                          onChange={(e) => patchDraft((p) => ({ ...p, gender_tag: e.target.value }))}
                          className="studio-select w-full h-8 px-2 text-xs"
                        >
                          <option value="1girl">女性</option>
                          <option value="1boy">男性</option>
                          <option value="1person">中性</option>
                        </select>
                      </div>
                      <div className="md:col-span-5">
                        <label className="text-[10.5px] text-studio-muted block mb-1">年龄与身形外观定位</label>
                        <input
                          type="text"
                          value={draft.age_appearance}
                          onChange={(e) => patchDraft((p) => ({ ...p, age_appearance: e.target.value }))}
                          placeholder="例如：18岁纤细少女、娇小柔和轮廓"
                          className="studio-input w-full h-8 px-2.5 text-xs"
                        />
                      </div>
                    </div>

                    <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
                      <div data-testid="char-tpl-tag-editor" className="space-y-1.5">
                        <label className="text-[10.5px] text-studio-muted block">
                          分类标签（输入后按回车或逗号添加，支持点选已有标签补全）
                        </label>
                        <div className="rounded-lg bg-studio-panel border border-studio-border p-1.5 flex items-center gap-1 flex-wrap focus-within:border-indigo-500">
                          {draft.tags.map((tg) => (
                            <span
                              key={tg}
                              className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md studio-badge-indigo text-[10.5px] font-medium"
                            >
                              <span>#{tg}</span>
                              <button
                                type="button"
                                onClick={() =>
                                  patchDraft((p) => ({
                                    ...p,
                                    tags: p.tags.filter((x) => x !== tg),
                                  }))
                                }
                                className="hover:text-rose-500"
                                title={`移除标签 ${tg}`}
                              >
                                <X className="w-2.5 h-2.5" />
                              </button>
                            </span>
                          ))}
                          <input
                            type="text"
                            data-testid="char-tpl-tag-input"
                            value={tagDraftInput}
                            onChange={(e) => {
                              const v = e.target.value;
                              if (/[，,;；]/.test(v)) {
                                const parsed = parseTagsText(v);
                                if (parsed.length > 0) {
                                  patchDraft((p) => ({
                                    ...p,
                                    tags: mergeTagsUnique(p.tags, parsed),
                                  }));
                                }
                                setTagDraftInput('');
                              } else {
                                setTagDraftInput(v);
                              }
                            }}
                            onKeyDown={(e) => {
                              if (e.key === 'Enter') {
                                e.preventDefault();
                                const parsed = parseTagsText(tagDraftInput);
                                if (parsed.length > 0) {
                                  patchDraft((p) => ({
                                    ...p,
                                    tags: mergeTagsUnique(p.tags, parsed),
                                  }));
                                  setTagDraftInput('');
                                }
                              } else if (e.key === 'Backspace' && !tagDraftInput && draft.tags.length > 0) {
                                patchDraft((p) => ({ ...p, tags: p.tags.slice(0, -1) }));
                              }
                            }}
                            placeholder={draft.tags.length === 0 ? '例如：科幻、少女、机器人、手绘水彩…' : '添加标签…'}
                            className="flex-1 min-w-[110px] h-6 bg-transparent text-xs text-studio-text outline-none px-1"
                          />
                        </div>
                        {/* Existing library tag quick-complete suggestions */}
                        {(() => {
                          const curLow = new Set(draft.tags.map((x) => x.toLowerCase()));
                          const suggestions = allTagCounts
                            .filter((tc) => !curLow.has(tc.tag.toLowerCase()))
                            .slice(0, 8);
                          if (suggestions.length === 0) return null;
                          return (
                            <div className="flex items-center gap-1 flex-wrap">
                              <span className="text-[10px] text-studio-muted">快速补全:</span>
                              {suggestions.map((tc) => (
                                <button
                                  key={tc.tag}
                                  type="button"
                                  onClick={() =>
                                    patchDraft((p) => ({
                                      ...p,
                                      tags: mergeTagsUnique(p.tags, [tc.tag]),
                                    }))
                                  }
                                  className="px-1.5 py-0.5 rounded bg-studio-panel hover:bg-studio-hover border border-studio-border text-[10px] text-studio-secondary hover:text-studio-text transition"
                                >
                                  + {tc.tag}
                                </button>
                              ))}
                            </div>
                          );
                        })()}
                      </div>
                      <div>
                        <label className="text-[10.5px] text-studio-muted block mb-1">角色定位与设定摘要</label>
                        <input
                          type="text"
                          value={draft.role_summary}
                          onChange={(e) => patchDraft((p) => ({ ...p, role_summary: e.target.value }))}
                          placeholder="角色身份、性格气质与核心背景…"
                          className="studio-input w-full h-8 px-2.5 text-xs"
                        />
                      </div>
                    </div>

                    {/* 6 Layered Visual Slots (Clean Chinese labels; anti-micro-drift safe placeholders!) */}
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                      {(
                        [
                          { k: 'head', label: '头部与发型', ph: '脸型、瞳色、发色、刘海分缝、眼镜或耳罩式配饰…' },
                          { k: 'upper', label: '上装特征', ph: '外套版型、领口剪裁、内搭衬衫、袖型与材质…' },
                          { k: 'lower', label: '下装与鞋履', ph: '裙装/裤装长度、袜饰与鞋款…' },
                          { k: 'signature_anchor', label: '标志性大轮廓锚点', ph: '醒目且抗漂移的大块面标志（复古黄铜耳饰/宽领结/机械关节/腕表…）' },
                          { k: 'canonical_palette', label: '标准配色板', ph: '全彩模式锁定色系（发色/瞳色/主衣色/辅色）' },
                          { k: 'monochrome_translation', label: '黑白网点转译', ph: '黑白模式发色高光与服装灰度网点层次' },
                        ] as const
                      ).map((slot) => (
                        <div key={slot.k}>
                          <label className="text-[10.5px] text-studio-muted block mb-1">{slot.label}</label>
                          <input
                            type="text"
                            value={draft.slots[slot.k]}
                            onChange={(e) =>
                              patchDraft((p) => ({
                                ...p,
                                slots: { ...p.slots, [slot.k]: e.target.value },
                              }))
                            }
                            placeholder={slot.ph}
                            className="studio-input w-full h-8 px-2.5 text-xs"
                          />
                        </div>
                      ))}
                    </div>

                    {/* Dedicated Consistency Control Notes Textarea */}
                    <div className="rounded-lg bg-studio-panel border border-indigo-500/35 p-2.5 space-y-1.5">
                      <div className="flex items-center justify-between gap-2">
                        <label className="text-[11px] font-semibold studio-accent-text">
                          一致性控制补充说明
                        </label>
                        <span className="text-[10px] text-studio-muted">
                          直接注入生图提示词，并在一键复用时随角色设定同步至目标项目
                        </span>
                      </div>
                      <textarea
                        rows={4}
                        data-testid="char-tpl-consistency-notes"
                        value={draft.consistency_notes}
                        onChange={(e) => patchDraft((p) => ({ ...p, consistency_notes: e.target.value }))}
                        placeholder="写明需要严格保持的大块面视觉锚点：如齐肩茉莉白短发两侧微内扣、不可变成双马尾、眼睛保持柔和冰蓝色、脖颈保持干净素净、服装领口保持淡金滚边与宽领结…"
                        className="studio-input w-full p-2.5 text-xs leading-relaxed resize-y"
                      />
                    </div>

                    {/* Optional State Variants Key-Value List */}
                    <div className="space-y-1.5">
                      <div className="flex items-center justify-between">
                        <span className="text-[10.5px] font-medium text-studio-secondary">
                          命名服装/状态变体描述 (state_variants · {draft.state_variants.length})
                        </span>
                        <button
                          type="button"
                          onClick={() =>
                            patchDraft((p) => ({
                              ...p,
                              state_variants: [...p.state_variants, { key: '', value: '' }],
                            }))
                          }
                          className="h-6 px-2 rounded bg-studio-panel hover:bg-studio-hover border border-studio-border text-[10.5px] text-studio-secondary hover:text-studio-text flex items-center gap-1"
                        >
                          <Plus className="w-3 h-3" />
                          <span>添加状态变体</span>
                        </button>
                      </div>
                      {draft.state_variants.map((row, idx) => (
                        <div key={idx} className="flex items-center gap-1.5">
                          <input
                            type="text"
                            value={row.key}
                            onChange={(e) =>
                              patchDraft((p) => ({
                                ...p,
                                state_variants: p.state_variants.map((r, i) =>
                                  i === idx ? { ...r, key: e.target.value } : r,
                                ),
                              }))
                            }
                            placeholder="状态键名，如 jk_rooftop"
                            className="studio-input w-36 h-7 px-2 text-[11px] font-mono"
                          />
                          <input
                            type="text"
                            value={row.value}
                            onChange={(e) =>
                              patchDraft((p) => ({
                                ...p,
                                state_variants: p.state_variants.map((r, i) =>
                                  i === idx ? { ...r, value: e.target.value } : r,
                                ),
                              }))
                            }
                            placeholder="该状态下的服装/发型/状态变化描述…"
                            className="studio-input flex-1 h-7 px-2 text-[11px]"
                          />
                          <button
                            type="button"
                            onClick={() =>
                              patchDraft((p) => ({
                                ...p,
                                state_variants: p.state_variants.filter((_, i) => i !== idx),
                              }))
                            }
                            className="w-7 h-7 rounded hover:bg-studio-panel flex items-center justify-center text-studio-muted hover:text-rose-500"
                          >
                            <Trash2 className="w-3 h-3" />
                          </button>
                        </div>
                      ))}
                    </div>
                  </div>

                  {/* SECTION C: Bound Model, LoRAs & Live Regeneration Studio */}
                  <div className="rounded-xl bg-studio-surface/45 border border-studio-border p-3.5 space-y-3.5">
                    <div className="flex items-center justify-between gap-2 flex-wrap">
                      <h3 className="text-xs font-semibold text-studio-text flex items-center gap-1.5">
                        <Layers className="w-3.5 h-3.5 studio-accent-text" />
                        <span>绑定生图模型、LoRA 与一键微调重绘</span>
                      </h3>
                      <div className="flex items-center gap-1 bg-studio-panel p-0.5 rounded-lg border border-studio-border">
                        {(
                          [
                            { id: 'comfyui', label: '本地 ComfyUI' },
                            { id: 'external_api', label: '外部生图 API' },
                          ] as { id: ProviderId; label: string }[]
                        ).map((prov) => (
                          <button
                            key={prov.id}
                            type="button"
                            onClick={() =>
                              patchGenParams({
                                provider: prov.id,
                                model:
                                  prov.id === 'comfyui'
                                    ? draft.generation_params.architecture === 'moss_image'
                                      ? MOSS_IMAGE_DEFAULTS.model
                                      : comfyModels[0] || ANIMA_DEFAULTS.model
                                    : draft.generation_params.api_type === 'openai_compat'
                                      ? 'gpt-image-1'
                                      : 'gemini-3.1-flash-image',
                              })
                            }
                            className={`h-6 px-2.5 rounded-md text-[11px] font-medium transition ${
                              draft.generation_params.provider === prov.id
                                ? 'bg-indigo-600 text-white'
                                : 'text-studio-secondary hover:text-studio-text'
                            }`}
                          >
                            {prov.label}
                          </button>
                        ))}
                      </div>
                    </div>

                    {draft.generation_params.provider === 'comfyui' && backends && !backends.comfyui.online && (
                      <div className="p-2 rounded-lg studio-badge-amber text-[11px] flex items-center gap-1.5">
                        <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
                        <span>当前本地 ComfyUI 未连接（仍可编辑并保存模板参数，启动后或切外部 API 即可重绘）。</span>
                      </div>
                    )}

                    {/* Core Engine Fields */}
                    {draft.generation_params.provider === 'comfyui' ? (
                      <div className="grid grid-cols-2 md:grid-cols-4 gap-2.5">
                        <div>
                          <label className="text-[10.5px] text-studio-muted block mb-1">架构 (Architecture)</label>
                          <select
                            data-testid="char-tpl-arch-select"
                            value={draft.generation_params.architecture}
                            onChange={(e) => handleSwitchArchitecture(e.target.value as ComfyArchitecture)}
                            className="studio-select w-full h-8 px-2 text-xs"
                          >
                            <option value="moss_image">MOSS-Image</option>
                            <option value="anima">Anima (UNET)</option>
                            <option value="sdxl">SDXL</option>
                            <option value="flux">Flux</option>
                            <option value="custom">Custom</option>
                          </select>
                        </div>
                        <div className="col-span-2 md:col-span-3">
                          <label className="text-[10.5px] text-studio-muted block mb-1">主模型 (Model / UNET)</label>
                          <select
                            value={draft.generation_params.model}
                            onChange={(e) => patchGenParams({ model: e.target.value })}
                            className="studio-select w-full h-8 px-2 text-xs font-mono"
                          >
                            {draft.generation_params.model &&
                              !comfyModels.includes(draft.generation_params.model) && (
                                <option value={draft.generation_params.model}>
                                  {draft.generation_params.model}
                                </option>
                              )}
                            {comfyModels.map((m) => (
                              <option key={m} value={m}>
                                {m}
                              </option>
                            ))}
                          </select>
                        </div>

                        <div>
                          <label className="text-[10.5px] text-studio-muted block mb-1">步数 Steps</label>
                          <input
                            type="number"
                            min={1}
                            max={100}
                            value={draft.generation_params.steps}
                            onChange={(e) =>
                              patchGenParams({ steps: parseInt(e.target.value, 10) || 28 })
                            }
                            className="studio-input w-full h-8 px-2 text-xs font-mono"
                          />
                        </div>
                        <div>
                          <label className="text-[10.5px] text-studio-muted block mb-1">引导 CFG</label>
                          <input
                            type="number"
                            step={0.5}
                            min={0.5}
                            max={30}
                            value={draft.generation_params.cfg}
                            onChange={(e) =>
                              patchGenParams({ cfg: parseFloat(e.target.value) || 3.0 })
                            }
                            className="studio-input w-full h-8 px-2 text-xs font-mono"
                          />
                        </div>
                        <div>
                          <label className="text-[10.5px] text-studio-muted block mb-1">采样器 Sampler</label>
                          <select
                            value={draft.generation_params.sampler_name}
                            onChange={(e) => patchGenParams({ sampler_name: e.target.value })}
                            className="studio-select w-full h-8 px-2 text-xs font-mono"
                          >
                            {!samplers.includes(draft.generation_params.sampler_name) && (
                              <option value={draft.generation_params.sampler_name}>
                                {draft.generation_params.sampler_name}
                              </option>
                            )}
                            {samplers.map((s) => (
                              <option key={s} value={s}>
                                {s}
                              </option>
                            ))}
                          </select>
                        </div>
                        <div>
                          <label className="text-[10.5px] text-studio-muted block mb-1">调度器 Scheduler</label>
                          <select
                            value={draft.generation_params.scheduler}
                            onChange={(e) => patchGenParams({ scheduler: e.target.value })}
                            className="studio-select w-full h-8 px-2 text-xs font-mono"
                          >
                            {!schedulers.includes(draft.generation_params.scheduler) && (
                              <option value={draft.generation_params.scheduler}>
                                {draft.generation_params.scheduler}
                              </option>
                            )}
                            {schedulers.map((s) => (
                              <option key={s} value={s}>
                                {s}
                              </option>
                            ))}
                          </select>
                        </div>
                      </div>
                    ) : (
                      <div className="grid grid-cols-1 md:grid-cols-3 gap-2.5">
                        <div>
                          <label className="text-[10.5px] text-studio-muted block mb-1">接口类型</label>
                          <select
                            value={draft.generation_params.api_type}
                            onChange={(e) =>
                              patchGenParams({
                                api_type: e.target.value,
                                model:
                                  e.target.value === 'openai_compat'
                                    ? 'gpt-image-1'
                                    : 'gemini-3.1-flash-image',
                              })
                            }
                            className="studio-select w-full h-8 px-2 text-xs"
                          >
                            <option value="nano_banana">Gemini / Nano Banana</option>
                            <option value="openai_compat">OpenAI 兼容 API</option>
                          </select>
                        </div>
                        <div>
                          <label className="text-[10.5px] text-studio-muted block mb-1">模型名</label>
                          <input
                            type="text"
                            value={draft.generation_params.model}
                            onChange={(e) => patchGenParams({ model: e.target.value })}
                            className="studio-input w-full h-8 px-2 text-xs font-mono"
                          />
                        </div>
                        <div>
                          <label className="text-[10.5px] text-studio-muted block mb-1">Base URL（可选）</label>
                          <input
                            type="text"
                            value={draft.generation_params.base_url}
                            onChange={(e) => patchGenParams({ base_url: e.target.value })}
                            placeholder="留空走默认官方地址"
                            className="studio-input w-full h-8 px-2 text-xs font-mono"
                          />
                        </div>
                      </div>
                    )}

                    {/* Resolution + Seed Row */}
                    <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5 items-end">
                      <div>
                        <label className="text-[10.5px] text-studio-muted block mb-1">宽度 Width</label>
                        <input
                          type="number"
                          step={16}
                          min={256}
                          max={2048}
                          value={draft.generation_params.width}
                          onChange={(e) =>
                            patchGenParams({ width: parseInt(e.target.value, 10) || 1264 })
                          }
                          className="studio-input w-full h-8 px-2 text-xs font-mono"
                        />
                      </div>
                      <div>
                        <label className="text-[10.5px] text-studio-muted block mb-1">高度 Height</label>
                        <input
                          type="number"
                          step={16}
                          min={256}
                          max={2048}
                          value={draft.generation_params.height}
                          onChange={(e) =>
                            patchGenParams({ height: parseInt(e.target.value, 10) || 848 })
                          }
                          className="studio-input w-full h-8 px-2 text-xs font-mono"
                        />
                      </div>
                      <div>
                        <label className="text-[10.5px] text-studio-muted block mb-1">随机种子 Seed (-1 随机)</label>
                        <input
                          type="number"
                          value={draft.generation_params.seed}
                          onChange={(e) =>
                            patchGenParams({
                              seed: e.target.value === '' ? -1 : parseInt(e.target.value, 10) || -1,
                            })
                          }
                          className="studio-input w-full h-8 px-2 text-xs font-mono"
                        />
                      </div>
                      <div className="flex items-center gap-1">
                        <button
                          type="button"
                          onClick={() => patchGenParams({ width: 1264, height: 848 })}
                          className="flex-1 h-8 rounded-md bg-studio-panel hover:bg-studio-hover border border-studio-border text-[10.5px] text-studio-secondary hover:text-studio-text"
                          title="3:2 角色三视图标准尺寸"
                        >
                          3:2 三视图
                        </button>
                        <button
                          type="button"
                          onClick={() => patchGenParams({ width: 1024, height: 1024 })}
                          className="flex-1 h-8 rounded-md bg-studio-panel hover:bg-studio-hover border border-studio-border text-[10.5px] text-studio-secondary hover:text-studio-text"
                          title="1:1 正方形单人/服装参考"
                        >
                          1:1 方图
                        </button>
                      </div>
                    </div>

                    {/* LoRA Stack Manager */}
                    <div className="rounded-lg bg-studio-panel border border-studio-border p-2.5 space-y-2">
                      <div className="flex items-center justify-between gap-2 flex-wrap">
                        <span className="text-[11px] font-semibold text-studio-secondary">
                          绑定画风 / 控制 LoRA 列表 ({draft.generation_params.loras.length})
                        </span>
                        <div className="flex items-center gap-1.5">
                          <select
                            value={loraToAdd}
                            onChange={(e) => setLoraToAdd(e.target.value)}
                            className="studio-select h-7 px-2 text-[11px] font-mono max-w-[240px]"
                          >
                            <option value="">选择本地 ComfyUI LoRA…</option>
                            {comfyLoras.map((l) => (
                              <option key={l.name} value={l.name}>
                                {l.display_name || l.name}
                              </option>
                            ))}
                          </select>
                          <button
                            type="button"
                            disabled={!loraToAdd}
                            onClick={() => handleAddLora(loraToAdd)}
                            className="h-7 px-2 rounded-md studio-soft-indigo-btn text-[11px] font-medium flex items-center gap-1 disabled:opacity-45"
                          >
                            <Plus className="w-3 h-3" />
                            <span>添加</span>
                          </button>
                        </div>
                      </div>

                      {draft.generation_params.loras.length === 0 ? (
                        <div className="text-[11px] text-studio-muted">未绑定额外画风 LoRA</div>
                      ) : (
                        <div className="space-y-1.5">
                          {draft.generation_params.loras.map((lora, idx) => (
                            <div
                              key={`${lora.name}-${idx}`}
                              className="rounded-md bg-studio-surface border border-studio-border px-2.5 py-1.5 flex items-center gap-2 text-[11px]"
                            >
                              <input
                                type="checkbox"
                                checked={lora.enabled !== false}
                                onChange={(e) =>
                                  patchGenParams({
                                    loras: draft.generation_params.loras.map((l, i) =>
                                      i === idx ? { ...l, enabled: e.target.checked } : l,
                                    ),
                                  })
                                }
                                className="accent-indigo-500 shrink-0"
                              />
                              <span className="font-mono text-studio-text truncate flex-1" title={lora.name}>
                                {lora.name}
                              </span>
                              <input
                                type="number"
                                step={0.05}
                                min={-2}
                                max={2}
                                value={lora.strength}
                                onChange={(e) =>
                                  patchGenParams({
                                    loras: draft.generation_params.loras.map((l, i) =>
                                      i === idx
                                        ? { ...l, strength: parseFloat(e.target.value) || 0 }
                                        : l,
                                    ),
                                  })
                                }
                                className="studio-input w-16 h-6 px-1.5 text-[11px] font-mono text-right shrink-0"
                              />
                              <button
                                type="button"
                                onClick={() =>
                                  patchGenParams({
                                    loras: draft.generation_params.loras.filter((_, i) => i !== idx),
                                  })
                                }
                                className="text-studio-muted hover:text-rose-500 shrink-0"
                                title="移除此 LoRA"
                              >
                                <Trash2 className="w-3.5 h-3.5" />
                              </button>
                            </div>
                          ))}
                        </div>
                      )}

                      {/* Optional Character-Specific LoRA */}
                      <div className="pt-1.5 border-t border-studio-border grid grid-cols-1 sm:grid-cols-12 gap-2 items-center">
                        <span className="sm:col-span-3 text-[10.5px] text-studio-muted">专属角色 LoRA（可选）</span>
                        <input
                          type="text"
                          value={draft.lora_name}
                          onChange={(e) => patchDraft((p) => ({ ...p, lora_name: e.target.value }))}
                          placeholder="角色 LoRA 文件名…"
                          className="studio-input sm:col-span-4 h-7 px-2 text-[11px] font-mono"
                        />
                        <input
                          type="text"
                          value={draft.lora_trigger}
                          onChange={(e) => patchDraft((p) => ({ ...p, lora_trigger: e.target.value }))}
                          placeholder="触发词 trigger…"
                          className="studio-input sm:col-span-3 h-7 px-2 text-[11px]"
                        />
                        <input
                          type="number"
                          step={0.05}
                          value={draft.lora_strength}
                          onChange={(e) =>
                            patchDraft((p) => ({ ...p, lora_strength: parseFloat(e.target.value) || 0.75 }))
                          }
                          className="studio-input sm:col-span-2 h-7 px-2 text-[11px] font-mono text-right"
                          title="角色 LoRA 权重"
                        />
                      </div>
                    </div>

                    {/* Prompt + Negative Prompt with Compile Helper */}
                    <div className="space-y-2">
                      <div className="flex items-center justify-between gap-2 flex-wrap">
                        <label className="text-[11px] font-semibold text-studio-secondary">
                          正向生图提示词 (prompt_natural)
                        </label>
                        <button
                          type="button"
                          data-testid="char-tpl-compile-prompt-btn"
                          disabled={Boolean(busyKey)}
                          onClick={() => void handleCompilePrompt()}
                          className="h-7 px-2.5 rounded-md studio-soft-indigo-btn text-[11px] font-medium flex items-center gap-1 disabled:opacity-50"
                        >
                          {busyKey === 'compile' ? (
                            <Loader2 className="w-3 h-3 animate-spin" />
                          ) : (
                            <Wand2 className="w-3 h-3" />
                          )}
                          <span>由人设文本自动编译提示词</span>
                        </button>
                      </div>
                      <textarea
                        rows={4}
                        data-testid="char-tpl-prompt-input"
                        value={draft.generation_params.prompt_natural}
                        onChange={(e) => patchGenParams({ prompt_natural: e.target.value })}
                        placeholder="点击上方「由人设文本自动编译提示词」自动组装三视图/服装/表情提示词，或手动微调…"
                        className="studio-input w-full p-2.5 text-xs leading-relaxed resize-y"
                      />
                      <div>
                        <label className="text-[10.5px] text-studio-muted block mb-1">
                          负向提示词 (negative_prompt)
                        </label>
                        <input
                          type="text"
                          value={draft.generation_params.negative_prompt}
                          onChange={(e) => patchGenParams({ negative_prompt: e.target.value })}
                          placeholder="low quality, worst quality, blurry, watermark, text..."
                          className="studio-input w-full h-8 px-2.5 text-xs"
                        />
                      </div>
                    </div>

                    {/* Live Regeneration Studio Panel */}
                    <div className="rounded-xl bg-studio-panel border border-indigo-500/35 p-3 space-y-2.5">
                      <div className="text-[11.5px] font-semibold text-studio-text flex items-center gap-1.5">
                        <Sparkles className="w-3.5 h-3.5 studio-accent-text" />
                        <span>微调并重新生图（自动加入本模板参考图画廊）</span>
                      </div>
                      <div className="grid grid-cols-1 md:grid-cols-12 gap-2">
                        <div className="md:col-span-3">
                          <label className="text-[10px] text-studio-muted block mb-0.5">新生成类型</label>
                          <select
                            data-testid="char-tpl-regen-kind"
                            value={regenKind}
                            onChange={(e) => setRegenKind(e.target.value as CharacterTemplateImageKind)}
                            className="studio-select w-full h-8 px-2 text-xs"
                          >
                            {IMAGE_KIND_OPTIONS.map((o) => (
                              <option key={o.id} value={o.id}>
                                {o.label}
                              </option>
                            ))}
                          </select>
                        </div>
                        <div className="md:col-span-3">
                          <label className="text-[10px] text-studio-muted block mb-0.5">新图标签（可选）</label>
                          <input
                            type="text"
                            data-testid="char-tpl-regen-label"
                            value={regenLabel}
                            onChange={(e) => setRegenLabel(e.target.value)}
                            placeholder="例如：秋冬大衣版"
                            className="studio-input w-full h-8 px-2 text-xs"
                          />
                        </div>
                        <div className="md:col-span-6">
                          <label className="text-[10px] text-studio-muted block mb-0.5">
                            微调指令（可选，换装/换造型时生效）
                          </label>
                          <input
                            type="text"
                            value={regenInstruction}
                            onChange={(e) => setRegenInstruction(e.target.value)}
                            placeholder="例如：更换为藏青色水手服与白色短袜，面部与发型完全不变"
                            className="studio-input w-full h-8 px-2.5 text-xs"
                          />
                        </div>
                      </div>

                      <div className="flex items-center justify-between gap-2 flex-wrap pt-1">
                        <div className="flex items-center gap-4 flex-wrap text-[11.5px] text-studio-secondary">
                          <label
                            className="flex items-center gap-1.5 cursor-pointer"
                            title="在 MOSS-Image 或外部 API 模式下将当前主图作为角色参考图传入，锁定同脸换装/换造型"
                          >
                            <input
                              type="checkbox"
                              data-testid="char-tpl-charref-toggle"
                              checked={regenUseCharRef}
                              onChange={(e) => setRegenUseCharRef(e.target.checked)}
                              className="accent-indigo-500"
                            />
                            <span>参考主图保持同脸换装/换造型</span>
                          </label>
                          <label className="flex items-center gap-1.5 cursor-pointer">
                            <input
                              type="checkbox"
                              checked={regenSetPrimary}
                              onChange={(e) => setRegenSetPrimary(e.target.checked)}
                              className="accent-indigo-500"
                            />
                            <span>生成后设为主图</span>
                          </label>
                        </div>

                        <button
                          type="button"
                          data-testid="char-tpl-regen-btn"
                          disabled={Boolean(busyKey)}
                          onClick={() => void handleRegenerate()}
                          className="h-9 px-4 rounded-lg bg-gradient-to-r from-indigo-600 to-violet-600 hover:from-indigo-500 hover:to-violet-500 text-white text-xs font-semibold flex items-center gap-1.5 shadow-sm shadow-indigo-500/25 disabled:opacity-50"
                        >
                          {busyKey === 'regen' ? (
                            <Loader2 className="w-4 h-4 animate-spin" />
                          ) : (
                            <Sparkles className="w-4 h-4" />
                          )}
                          <span>{busyKey === 'regen' ? '正在按参数生图…' : '按当前参数重新生图'}</span>
                        </button>
                      </div>
                    </div>
                  </div>
                </div>
              </>
            )}
          </section>
        </div>
        )}
      </div>

      {/* Full-Screen Zoom Lightbox (Escape closes ONLY this lightbox!) */}
      {lightboxImg && (
        <div
          data-testid="char-tpl-lightbox"
          className="fixed inset-0 z-[60] bg-black/85 backdrop-blur-sm flex items-center justify-center p-4 sm:p-6"
          onClick={(e) => {
            e.stopPropagation();
            setLightboxImg(null);
          }}
        >
          <div
            className="w-full max-w-6xl max-h-[92vh] rounded-2xl bg-studio-panel border border-studio-borderStrong shadow-2xl overflow-hidden flex flex-col"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="px-4 py-3 border-b border-studio-border flex items-center justify-between gap-3">
              <div className="flex items-center gap-2 min-w-0">
                <span
                  className={`px-2 py-0.5 rounded text-[11px] font-medium ${
                    (KIND_META_MAP[lightboxImg.kind] || KIND_META_MAP.other).badgeClass
                  }`}
                >
                  {(KIND_META_MAP[lightboxImg.kind] || KIND_META_MAP.other).label}
                </span>
                <span className="text-sm font-semibold text-studio-text truncate">{lightboxImg.label}</span>
                <span className="text-[11px] font-mono text-studio-muted">
                  {lightboxImg.width}×{lightboxImg.height}
                </span>
                {lightboxImg.is_primary && (
                  <span className="px-1.5 py-0.5 rounded studio-badge-amber text-[10px] font-semibold flex items-center gap-0.5">
                    <Check className="w-2.5 h-2.5" />
                    主图
                  </span>
                )}
              </div>
              <button
                type="button"
                onClick={() => setLightboxImg(null)}
                className="w-8 h-8 rounded-lg hover:bg-studio-surface flex items-center justify-center text-studio-secondary hover:text-studio-text"
                title="关闭大图 (ESC)"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <div className="flex-1 overflow-auto bg-white flex items-center justify-center p-3">
              <img
                src={lightboxImg.url}
                alt={lightboxImg.label}
                className="max-w-full max-h-[78vh] object-contain"
              />
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
