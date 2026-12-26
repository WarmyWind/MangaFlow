import React, { useEffect, useState } from 'react';
import {
  BookOpen,
  Check,
  Cpu,
  FileText,
  FolderPlus,
  Image as ImageIcon,
  Loader2,
  MapPin,
  Palette,
  Plus,
  Save,
  Settings2,
  ShieldCheck,
  Sliders,
  Trash2,
  Upload,
  Users,
  X,
} from 'lucide-react';
import { studioApi } from '../api/client';
import { DriftLintBadge } from './DriftLintBadge';
import { autoCleanCharacterDriftLocal, lintCharacterDriftLocal } from '../utils/driftLinter';
import { ANIMA_DEFAULTS, MOSS_IMAGE_DEFAULTS, normalizeProviderId } from '../utils/formatters';
import type {
  BackendCapabilities,
  ComfyArchitecture,
  LoraBinding,
  ProjectCharacterConfig,
  ProjectConfig,
  ProjectGenerationDefaults,
  ProjectLocationConfig,
  ProviderId,
  StylePreset,
  WorkspaceSource,
} from '../types/studio';

interface ProjectSettingsModalProps {
  open: boolean;
  mode: 'edit' | 'create';
  projectId: string | null;
  backends: BackendCapabilities | null;
  styles: StylePreset[];
  workspaceSources: { novels: WorkspaceSource[]; comics: WorkspaceSource[] };
  onClose: () => void;
  onSaved: (cfg: ProjectConfig, created: boolean) => void;
}

type SettingsTab = 'script' | 'bible' | 'style' | 'engine';

function makeDefaultGenDefaults(backends: BackendCapabilities | null): ProjectGenerationDefaults {
  const unets = backends?.comfyui.unets || [];
  const defaultAnima =
    unets.find((u) => u.toLowerCase().includes('oneobsession') || u.toLowerCase().includes('anima')) ||
    'oneObsessionBranch_matureAnimaV1.safetensors';
  return {
    provider: 'comfyui',
    architecture: 'anima',
    model: defaultAnima,
    clip_name: ANIMA_DEFAULTS.clip_name,
    clip_device: 'default',
    vae_name: ANIMA_DEFAULTS.vae_name,
    vae_tiled: false,
    steps: ANIMA_DEFAULTS.steps,
    cfg: ANIMA_DEFAULTS.cfg,
    sampler_name: ANIMA_DEFAULTS.sampler_name,
    scheduler: ANIMA_DEFAULTS.scheduler,
    denoise: 0.65,
    flow_shift: null,
    loras: [],
    planner_mode: 'auto',
    api_type: 'nano_banana',
    base_url: '',
    api_key: '',
    protocol: 'interactions',
    image_size: '2K',
    moss_use_json_layout: true,
    moss_skip_neg_layer: 22,
    moss_kv_cache: true,
    moss_charref_lora: 'moss_image_charref_v2.safetensors',
    moss_charref_strength: 0.9,
    moss_image_strength: 1.15,
    moss_charref_crop_single_view: true,
    moss_edit_node_mode: 'auto',
    moss_edit_format: 'auto',
    bg_dedetail_enabled: false,
    bg_dedetail_denoise: 0.68,
    bg_dedetail_tweaker_lora: 'MOSS\\Style\\moss_context_detaile_tweaker_20261018_rank2.safetensors',
    bg_dedetail_tweaker_strength: -0.95,
    bg_dedetail_style_lora: 'MOSS\\Style\\dayama_MOSS_LoKr_v2.safetensors',
    bg_dedetail_style_strength: 0.5,
    bg_dedetail_fg_expand: 8,
    bg_dedetail_feather: 6.0,
    bg_dedetail_steps: 18,
    bg_dedetail_cfg: 2.4,
    bg_dedetail_prompt: '',
  };
}

export const ProjectSettingsModal: React.FC<ProjectSettingsModalProps> = ({
  open,
  mode,
  projectId,
  backends,
  styles,
  workspaceSources,
  onClose,
  onSaved,
}) => {
  const [tab, setTab] = useState<SettingsTab>('script');
  const [loading, setLoading] = useState(false);
  const [saving, setSaving] = useState(false);
  const [errorMsg, setErrorMsg] = useState('');
  const [uploadingCharId, setUploadingCharId] = useState<string | null>(null);

  // Form state
  const [title, setTitle] = useState('');
  const [customId, setCustomId] = useState('');
  const [projMode, setProjMode] = useState<'novel2manga' | 'manga2manga'>('novel2manga');
  const [language, setLanguage] = useState('zh');
  const [sourcePath, setSourcePath] = useState('');
  const [sourceStory, setSourceStory] = useState('');
  const [cursorOffset, setCursorOffset] = useState(0);
  const [progressInfo, setProgressInfo] = useState<ProjectConfig['progress'] | null>(null);

  const [characters, setCharacters] = useState<ProjectCharacterConfig[]>([]);
  const [locations, setLocations] = useState<ProjectLocationConfig[]>([]);

  const [stylePreset, setStylePreset] = useState('monochrome_seinen');
  const [colorMode, setColorMode] = useState('monochrome');
  const [readingDir, setReadingDir] = useState('rtl');
  const [textOrient, setTextOrient] = useState('vertical');
  const [artStyle, setArtStyle] = useState('');
  const [extraPositive, setExtraPositive] = useState('');
  const [extraNegative, setExtraNegative] = useState('');
  const [enablePopOut, setEnablePopOut] = useState(true);
  const [bgFocusStrength, setBgFocusStrength] = useState(0.65);

  const [genDefaults, setGenDefaults] = useState<ProjectGenerationDefaults>(() =>
    makeDefaultGenDefaults(backends),
  );
  const [loraToAdd, setLoraToAdd] = useState('');
  const [recompilePrompts, setRecompilePrompts] = useState(false);

  useEffect(() => {
    if (!open) return;
    setErrorMsg('');
    setRecompilePrompts(false);

    if (mode === 'create') {
      setTab('script');
      setTitle('');
      setCustomId('');
      setProjMode('novel2manga');
      setLanguage('zh');
      setSourcePath('');
      setSourceStory('');
      setCursorOffset(0);
      setProgressInfo(null);
      setCharacters([]);
      setLocations([]);
      setStylePreset('monochrome_seinen');
      setColorMode('monochrome');
      setReadingDir('rtl');
      setTextOrient('vertical');
      setArtStyle('');
      setExtraPositive('');
      setExtraNegative('');
      setEnablePopOut(true);
      setBgFocusStrength(0.65);
      setGenDefaults(makeDefaultGenDefaults(backends));
      return;
    }

    if (!projectId) return;
    let cancelled = false;
    setLoading(true);
    void studioApi
      .getProjectConfig(projectId)
      .then((cfg) => {
        if (cancelled) return;
        setTitle(cfg.title || projectId);
        setProjMode(cfg.mode === 'manga2manga' ? 'manga2manga' : 'novel2manga');
        setLanguage(cfg.language || 'zh');
        setSourcePath(cfg.script.source_path || '');
        setSourceStory(cfg.script.source_story || '');
        setCursorOffset(cfg.script.cursor_char_offset || 0);
        setProgressInfo(cfg.progress);
        setCharacters(cfg.characters || []);
        setLocations(cfg.locations || []);
        setStylePreset(String(cfg.style?.preset || 'monochrome_seinen'));
        setColorMode(String(cfg.style?.color_mode || 'monochrome'));
        setReadingDir(String(cfg.style?.reading_direction || 'rtl'));
        setTextOrient(String(cfg.style?.text_orientation || 'vertical'));
        setArtStyle(String(cfg.style?.art_style || ''));
        setExtraPositive(String(cfg.style?.extra_positive || ''));
        setExtraNegative(String(cfg.style?.extra_negative || ''));
        setEnablePopOut(cfg.style?.enable_pop_out !== false);
        setBgFocusStrength(
          typeof cfg.style?.bg_focus_strength === 'number' ? cfg.style.bg_focus_strength : 0.65,
        );
        const mergedGen = { ...makeDefaultGenDefaults(backends), ...cfg.generation_defaults };
        mergedGen.provider = normalizeProviderId(mergedGen.provider, {
          api_key: mergedGen.api_key,
          base_url: mergedGen.base_url,
          model: mergedGen.model,
        });
        setGenDefaults(mergedGen);
      })
      .catch((e) => {
        if (!cancelled) setErrorMsg(e instanceof Error ? e.message : String(e));
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [backends, mode, open, projectId]);

  if (!open) return null;

  const comfy = backends?.comfyui;
  const availableModels = comfy ? [...(comfy.unets || []), ...(comfy.checkpoints || [])] : [];
  const availableLoras = comfy?.loras || [];
  const mossLoras = availableLoras.filter((l) => l.is_moss || l.name.toLowerCase().includes('moss'));

  const handleImportWorkspaceNovel = async (src: WorkspaceSource) => {
    setErrorMsg('');
    try {
      const insp = await studioApi.inspectSource(src.path, 'novel');
      setSourcePath(src.path);
      if (!title.trim()) setTitle(src.name.replace(/\.(txt|md)$/i, ''));
      if ('excerpt' in insp && insp.excerpt && !sourceStory.trim()) {
        setSourceStory(insp.excerpt);
      }
    } catch (e) {
      setErrorMsg(e instanceof Error ? e.message : String(e));
    }
  };

  const handleAddCharacter = () => {
    const idx = characters.length + 1;
    setCharacters([
      ...characters,
      {
        id: `char_${idx}`,
        name: `角色 ${idx}`,
        role_summary: '',
        gender_tag: '1girl',
        age_appearance: '',
        slots: {
          head: '',
          upper: '',
          lower: '',
          signature_anchor: '',
          monochrome_translation: '',
          canonical_palette: '',
        },
        state_variants: {},
        state_reference_paths: {},
        reference_sheet_path: '',
        ref_url: '',
        lora_name: '',
        lora_strength: 0.75,
        lora_trigger: '',
      },
    ]);
  };

  const handleUpdateChar = (idx: number, patch: Partial<ProjectCharacterConfig>) => {
    setCharacters((prev) => prev.map((c, i) => (i === idx ? { ...c, ...patch } : c)));
  };

  const handleUpdateCharSlot = (
    idx: number,
    slotKey: keyof ProjectCharacterConfig['slots'],
    val: string,
  ) => {
    setCharacters((prev) =>
      prev.map((c, i) => (i === idx ? { ...c, slots: { ...c.slots, [slotKey]: val } } : c)),
    );
  };

  const handleUploadCharRef = async (charIdx: number, files: FileList | null) => {
    if (!files || !files[0] || !projectId || mode === 'create') return;
    const ch = characters[charIdx];
    setUploadingCharId(ch.id);
    setErrorMsg('');
    try {
      // Ensure character exists in manifest first
      await studioApi.updateProjectConfig(projectId, { characters });
      const res = await studioApi.uploadCharacterRef(projectId, ch.id, files[0]);
      handleUpdateChar(charIdx, {
        reference_sheet_path: res.reference_sheet_path,
        ref_url: `${res.ref_url}?t=${Date.now()}`,
      });
    } catch (e) {
      setErrorMsg(e instanceof Error ? e.message : String(e));
    } finally {
      setUploadingCharId(null);
    }
  };

  const handleAddLocation = () => {
    const idx = locations.length + 1;
    setLocations([
      ...locations,
      {
        id: `loc_${idx}`,
        name: `场景 ${idx}`,
        time_of_day: 'day',
        lighting: '',
        architecture_and_props: '',
        monochrome_translation: '',
        reference_sheet_paths: {},
        ref_url: '',
      },
    ]);
  };

  const handleSwitchProvider = (nextProv: ProviderId) => {
    setGenDefaults((prev) => {
      if (nextProv === 'comfyui') {
        const isMoss = prev.architecture === 'moss_image';
        const fallbackModel = isMoss
          ? MOSS_IMAGE_DEFAULTS.model
          : availableModels[0] || ANIMA_DEFAULTS.model;
        const isLocal = availableModels.includes(prev.model) || /\.(safetensors|ckpt|gguf|pt)$/i.test(prev.model);
        return {
          ...prev,
          provider: 'comfyui',
          model: isLocal ? prev.model : fallbackModel,
        };
      }
      const nextApiType = prev.api_type === 'openai_compat' ? 'openai_compat' : 'nano_banana';
      const list =
        nextApiType === 'openai_compat'
          ? backends?.external_api.openai_models || []
          : backends?.external_api.nano_banana_models || [];
      const fallbackExt = list[0]?.id || (nextApiType === 'openai_compat' ? 'gpt-image-1' : 'gemini-3.1-flash-image');
      const isExtModel = prev.model && !/\.(safetensors|ckpt|gguf|pt)$/i.test(prev.model) && !prev.model.startsWith('agy-');
      return {
        ...prev,
        provider: 'external_api',
        api_type: nextApiType,
        protocol: prev.protocol || 'interactions',
        model: isExtModel ? prev.model : fallbackExt,
      };
    });
  };

  const handleSwitchArchitecture = (nextArch: ComfyArchitecture) => {
    const isMoss = nextArch === 'moss_image';
    setGenDefaults((prev) => ({
      ...prev,
      architecture: nextArch,
      model: isMoss
        ? MOSS_IMAGE_DEFAULTS.model
        : nextArch === 'anima'
          ? ANIMA_DEFAULTS.model
          : prev.model,
      clip_name: isMoss ? MOSS_IMAGE_DEFAULTS.clip_name : ANIMA_DEFAULTS.clip_name,
      vae_name: isMoss ? MOSS_IMAGE_DEFAULTS.vae_name : ANIMA_DEFAULTS.vae_name,
      steps: isMoss ? MOSS_IMAGE_DEFAULTS.steps : ANIMA_DEFAULTS.steps,
      cfg: isMoss ? MOSS_IMAGE_DEFAULTS.cfg : ANIMA_DEFAULTS.cfg,
      sampler_name: isMoss ? MOSS_IMAGE_DEFAULTS.sampler_name : ANIMA_DEFAULTS.sampler_name,
      scheduler: isMoss ? MOSS_IMAGE_DEFAULTS.scheduler : ANIMA_DEFAULTS.scheduler,
      flow_shift: isMoss ? MOSS_IMAGE_DEFAULTS.flow_shift : null,
    }));
  };

  const handleAddDefaultLora = () => {
    if (!loraToAdd) return;
    if (genDefaults.loras.some((l) => l.name === loraToAdd)) return;
    const next: LoraBinding = { name: loraToAdd, strength: 0.75, enabled: true };
    setGenDefaults((prev) => ({ ...prev, loras: [...prev.loras, next] }));
    setLoraToAdd('');
  };

  const handleSave = async () => {
    if (!title.trim()) {
      setErrorMsg('请输入项目标题');
      setTab('script');
      return;
    }
    setSaving(true);
    setErrorMsg('');
    try {
      const stylePayload = {
        preset: stylePreset,
        color_mode: colorMode,
        reading_direction: readingDir,
        text_orientation: textOrient,
        art_style: artStyle || undefined,
        extra_positive: extraPositive,
        extra_negative: extraNegative,
        enable_pop_out: enablePopOut,
        bg_focus_strength: bgFocusStrength,
      };
      if (mode === 'create') {
        const created = await studioApi.createProject({
          title: title.trim(),
          project_id: customId.trim() || undefined,
          mode: projMode,
          language,
          source_path: sourcePath.trim(),
          source_story: sourceStory,
          style_preset: stylePreset,
          style: stylePayload,
          characters,
          locations,
          generation_defaults: genDefaults,
        });
        onSaved(created, true);
        onClose();
      } else if (projectId) {
        const updated = await studioApi.updateProjectConfig(projectId, {
          title: title.trim(),
          mode: projMode,
          language,
          script: {
            source_path: sourcePath.trim(),
            source_story: sourceStory,
            cursor_char_offset: cursorOffset,
          },
          style: stylePayload,
          characters,
          locations,
          generation_defaults: genDefaults,
          recompile_prompts: recompilePrompts,
        });
        onSaved(updated, false);
        onClose();
      }
    } catch (e) {
      setErrorMsg(e instanceof Error ? e.message : String(e));
    } finally {
      setSaving(false);
    }
  };

  const progressPct =
    sourceStory.length > 0 ? Math.min(100, Math.round((cursorOffset / sourceStory.length) * 100)) : 0;

  return (
    <div
      data-testid="project-settings-modal"
      className="fixed inset-0 z-50 bg-black/65 backdrop-blur-sm flex items-center justify-center p-3 lg:p-5"
    >
      <div className="w-full max-w-5xl max-h-[90vh] rounded-2xl bg-studio-panel border border-studio-borderStrong shadow-float flex flex-col overflow-hidden">
        {/* Header */}
        <div className="h-14 px-5 border-b border-studio-border flex items-center justify-between gap-4 shrink-0">
          <div className="flex items-center gap-2.5">
            <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-indigo-500 to-cyan-600 flex items-center justify-center shadow-sm">
              {mode === 'create' ? (
                <FolderPlus className="w-4 h-4 text-white" />
              ) : (
                <Settings2 className="w-4 h-4 text-white" />
              )}
            </div>
            <div>
              <h2 className="text-sm font-semibold text-studio-text">
                {mode === 'create' ? '新建漫画项目（自定义持久化设定）' : `项目设定中心 · ${title || projectId}`}
              </h2>
              <p className="text-[11px] text-studio-muted">
                持久化保存剧本、人设、画风与引擎配置，后续增量续写与按页重绘自动沿用
              </p>
            </div>
          </div>

          <button
            type="button"
            onClick={onClose}
            className="w-8 h-8 rounded-lg hover:bg-studio-surface flex items-center justify-center text-studio-muted hover:text-studio-text"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Navigation Tabs */}
        <div className="px-5 py-2 border-b border-studio-border bg-studio-surface/50 flex items-center gap-1.5 shrink-0 overflow-x-auto">
          {(
            [
              { id: 'script', label: '基础与剧本', icon: <FileText className="w-3.5 h-3.5" /> },
              { id: 'bible', label: `角色与场景 (${characters.length}/${locations.length})`, icon: <Users className="w-3.5 h-3.5" /> },
              { id: 'style', label: '画风与排版', icon: <Palette className="w-3.5 h-3.5" /> },
              { id: 'engine', label: '引擎与一致性', icon: <Cpu className="w-3.5 h-3.5" /> },
            ] as { id: SettingsTab; label: string; icon: React.ReactNode }[]
          ).map((t) => (
            <button
              key={t.id}
              type="button"
              data-testid={`project-settings-tab-${t.id}`}
              onClick={() => setTab(t.id)}
              className={`h-8 px-3 rounded-lg text-xs font-medium flex items-center gap-1.5 whitespace-nowrap transition ${
                tab === t.id
                  ? 'bg-indigo-600 text-white shadow-sm'
                  : 'text-studio-secondary hover:text-studio-text hover:bg-studio-surface'
              }`}
            >
              {t.icon}
              <span>{t.label}</span>
            </button>
          ))}
        </div>

        {/* Body */}
        <div className="flex-1 min-h-0 overflow-y-auto studio-scroll p-5">
          {loading ? (
            <div className="py-16 flex items-center justify-center gap-2 text-xs text-studio-muted">
              <Loader2 className="w-4 h-4 animate-spin" />
              <span>正在加载项目持久化设定…</span>
            </div>
          ) : tab === 'script' ? (
            <div className="space-y-4">
              <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
                <div className="md:col-span-2">
                  <label className="text-[11px] font-semibold text-studio-secondary block mb-1">项目标题</label>
                  <input
                    type="text"
                    data-testid="project-settings-title"
                    value={title}
                    onChange={(e) => setTitle(e.target.value)}
                    placeholder="例如：她的爱已经烧录进了电路板"
                    className="studio-input w-full h-9 px-3 text-xs"
                  />
                </div>
                {mode === 'create' ? (
                  <div>
                    <label className="text-[11px] font-semibold text-studio-secondary block mb-1">
                      项目目录 ID（留空自动生成）
                    </label>
                    <input
                      type="text"
                      value={customId}
                      onChange={(e) => setCustomId(e.target.value)}
                      placeholder="例如：circuit_love_moss"
                      className="studio-input w-full h-9 px-3 text-xs font-mono"
                    />
                  </div>
                ) : (
                  <div>
                    <label className="text-[11px] font-semibold text-studio-secondary block mb-1">创作模式 / 语言</label>
                    <div className="grid grid-cols-2 gap-1.5">
                      <select
                        value={projMode}
                        onChange={(e) => setProjMode(e.target.value as 'novel2manga' | 'manga2manga')}
                        className="studio-select h-9 px-2 text-xs"
                      >
                        <option value="novel2manga">小说漫改</option>
                        <option value="manga2manga">漫画重绘</option>
                      </select>
                      <select
                        value={language}
                        onChange={(e) => setLanguage(e.target.value)}
                        className="studio-select h-9 px-2 text-xs"
                      >
                        <option value="zh">中文 (zh)</option>
                        <option value="ja">日文 (ja)</option>
                        <option value="en">英文 (en)</option>
                      </select>
                    </div>
                  </div>
                )}
              </div>

              {progressInfo && (
                <div className="rounded-xl bg-studio-surface/80 border border-studio-border p-3 flex flex-wrap items-center justify-between gap-3 text-xs">
                  <div className="flex items-center gap-3">
                    <span className="font-semibold text-studio-text">当前连载进度：</span>
                    <span className="px-2 py-0.5 rounded studio-badge-emerald font-mono">
                      已绘 {progressInfo.completed_pages.length} 页
                    </span>
                    <span className="px-2 py-0.5 rounded studio-badge-amber font-mono">
                      待绘 {progressInfo.pending_pages.length} 页
                    </span>
                    <span className="text-studio-muted font-mono">
                      剧本游标 {cursorOffset.toLocaleString()} / {sourceStory.length.toLocaleString()} 字 ({progressPct}%)
                    </span>
                  </div>
                  <div className="flex items-center gap-2">
                    <label className="text-[11px] text-studio-muted">续写字符游标：</label>
                    <input
                      type="number"
                      min={0}
                      max={Math.max(0, sourceStory.length)}
                      value={cursorOffset}
                      onChange={(e) => setCursorOffset(Math.max(0, parseInt(e.target.value, 10) || 0))}
                      className="studio-input w-24 h-7 px-2 text-xs font-mono"
                    />
                  </div>
                </div>
              )}

              <div>
                <label className="text-[11px] font-semibold text-studio-secondary block mb-1">
                  关联原著小说 / 源文件本地路径
                </label>
                <input
                  type="text"
                  value={sourcePath}
                  onChange={(e) => setSourcePath(e.target.value)}
                  placeholder="可选：选择或输入本地小说 / 漫画文件路径"
                  className="studio-input w-full h-9 px-3 text-xs font-mono"
                />
                {workspaceSources.novels.length > 0 && (
                  <div className="mt-2 flex flex-wrap gap-1.5 items-center">
                    <span className="text-[11px] text-studio-muted">工作区小说快速关联：</span>
                    {workspaceSources.novels.map((src) => (
                      <button
                        key={src.path}
                        type="button"
                        onClick={() => void handleImportWorkspaceNovel(src)}
                        className={`h-6 px-2 rounded-md text-[11px] border transition ${
                          sourcePath === src.path
                            ? 'studio-badge-indigo font-medium'
                            : 'bg-studio-surface border-studio-border text-studio-secondary hover:text-studio-text'
                        }`}
                      >
                        {src.name}
                      </button>
                    ))}
                  </div>
                )}
              </div>

              <div>
                <div className="flex items-center justify-between mb-1">
                  <label className="text-[11px] font-semibold text-studio-secondary">
                    项目完整剧本 / 原著正文（续写新页时按游标自动切分）
                  </label>
                  <span className="text-[11px] font-mono text-studio-muted">
                    {sourceStory.length.toLocaleString()} 字符
                  </span>
                </div>
                <textarea
                  rows={10}
                  data-testid="project-settings-story"
                  value={sourceStory}
                  onChange={(e) => setSourceStory(e.target.value)}
                  placeholder="粘贴或编辑本项目专属小说正文与剧本大纲，后续每次「续写下几页」都会沿用这里的剧情与设定…"
                  className="studio-input w-full p-3 text-xs leading-relaxed resize-y"
                />
              </div>
            </div>
          ) : tab === 'bible' ? (
            <div className="space-y-6">
              {/* Characters */}
              <div className="space-y-3">
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-1.5 text-xs font-semibold text-studio-text">
                    <Users className="w-4 h-4 studio-accent-text" />
                    <span>角色视觉圣经（分层外貌锁定 + 参考图 + 角色 LoRA）</span>
                  </div>
                  <button
                    type="button"
                    data-testid="add-character-btn"
                    onClick={handleAddCharacter}
                    className="h-7 px-2.5 rounded-lg studio-soft-indigo-btn text-xs font-medium flex items-center gap-1"
                  >
                    <Plus className="w-3.5 h-3.5" />
                    <span>新增角色</span>
                  </button>
                </div>

                {characters.length === 0 ? (
                  <div className="rounded-xl border border-dashed border-studio-border p-6 text-center text-xs text-studio-muted">
                    暂无角色设定，点击右上角「新增角色」添加核心人物与外观锚点。
                  </div>
                ) : (
                  <div className="space-y-3">
                    {characters.map((ch, idx) => (
                      <div
                        key={`${ch.id}_${idx}`}
                        className="rounded-xl bg-studio-surface/75 border border-studio-border p-3.5 space-y-3"
                      >
                        <div className="flex items-start gap-3">
                          {/* Character Ref Thumbnail & Upload */}
                          <div className="w-20 shrink-0 space-y-1.5">
                            <div className="w-20 h-24 rounded-lg bg-studio-app border border-studio-border overflow-hidden flex items-center justify-center">
                              {ch.ref_url ? (
                                <img src={ch.ref_url} alt={ch.name} className="w-full h-full object-cover" />
                              ) : (
                                <ImageIcon className="w-5 h-5 text-studio-muted" />
                              )}
                            </div>
                            {mode === 'edit' && projectId && (
                              <label className="w-full h-6 rounded-md bg-studio-panel hover:bg-studio-hover border border-studio-border text-[10px] font-medium text-studio-secondary hover:text-studio-text flex items-center justify-center gap-1 cursor-pointer">
                                {uploadingCharId === ch.id ? (
                                  <Loader2 className="w-3 h-3 animate-spin" />
                                ) : (
                                  <Upload className="w-3 h-3" />
                                )}
                                <span>上传参考图</span>
                                <input
                                  type="file"
                                  accept=".png,.jpg,.jpeg,.webp"
                                  className="hidden"
                                  onChange={(e) => void handleUploadCharRef(idx, e.target.files)}
                                />
                              </label>
                            )}
                          </div>

                          {/* Character Fields */}
                          <div className="flex-1 min-w-0 space-y-2">
                            <div className="grid grid-cols-12 gap-2">
                              <input
                                type="text"
                                value={ch.name}
                                onChange={(e) => handleUpdateChar(idx, { name: e.target.value })}
                                placeholder="角色名"
                                className="studio-input col-span-4 h-8 px-2.5 text-xs font-semibold"
                              />
                              <input
                                type="text"
                                value={ch.id}
                                onChange={(e) => handleUpdateChar(idx, { id: e.target.value })}
                                placeholder="char_id"
                                className="studio-input col-span-3 h-8 px-2 text-xs font-mono"
                              />
                              <select
                                value={ch.gender_tag}
                                onChange={(e) => handleUpdateChar(idx, { gender_tag: e.target.value })}
                                className="studio-select col-span-2 h-8 px-2 text-xs"
                              >
                                <option value="1girl">女性</option>
                                <option value="1boy">男性</option>
                                <option value="1other">中性</option>
                              </select>
                              <input
                                type="text"
                                value={ch.role_summary}
                                onChange={(e) => handleUpdateChar(idx, { role_summary: e.target.value })}
                                placeholder="角色定位/简介"
                                className="studio-input col-span-2 h-8 px-2 text-xs"
                              />
                              <button
                                type="button"
                                onClick={() => setCharacters((prev) => prev.filter((_, i) => i !== idx))}
                                className="col-span-1 h-8 rounded-lg hover:bg-rose-500/15 text-studio-muted hover:text-rose-400 flex items-center justify-center"
                                title="删除角色"
                              >
                                <Trash2 className="w-3.5 h-3.5" />
                              </button>
                            </div>

                            <DriftLintBadge
                              warnings={lintCharacterDriftLocal(ch)}
                              characterId={`settings-${ch.id}`}
                              showCleanBadge={false}
                              onAutoOptimize={() => {
                                const cleaned = autoCleanCharacterDriftLocal(ch);
                                handleUpdateChar(idx, { slots: cleaned.slots });
                              }}
                            />

                            <div className="grid grid-cols-1 md:grid-cols-2 gap-2">
                              <input
                                type="text"
                                value={ch.slots.head}
                                onChange={(e) => handleUpdateCharSlot(idx, 'head', e.target.value)}
                                placeholder="头部 / 发型 / 五官"
                                className="studio-input h-8 px-2.5 text-[11.5px]"
                              />
                              <input
                                type="text"
                                value={ch.slots.upper}
                                onChange={(e) => handleUpdateCharSlot(idx, 'upper', e.target.value)}
                                placeholder="上装服饰"
                                className="studio-input h-8 px-2.5 text-[11.5px]"
                              />
                              <input
                                type="text"
                                value={ch.slots.lower}
                                onChange={(e) => handleUpdateCharSlot(idx, 'lower', e.target.value)}
                                placeholder="下装 / 鞋履"
                                className="studio-input h-8 px-2.5 text-[11.5px]"
                              />
                              <input
                                type="text"
                                value={ch.slots.signature_anchor}
                                onChange={(e) => handleUpdateCharSlot(idx, 'signature_anchor', e.target.value)}
                                placeholder="核心大轮廓一致性锚点"
                                className="studio-input h-8 px-2.5 text-[11.5px]"
                              />
                            </div>

                            <div className="grid grid-cols-12 gap-2 items-center">
                              <input
                                type="text"
                                value={ch.lora_name}
                                onChange={(e) => handleUpdateChar(idx, { lora_name: e.target.value })}
                                placeholder="可选专属角色 LoRA 文件名"
                                className="studio-input col-span-8 h-7 px-2 text-[11px] font-mono"
                              />
                              <input
                                type="number"
                                step={0.05}
                                min={0}
                                max={1.5}
                                value={ch.lora_strength}
                                onChange={(e) =>
                                  handleUpdateChar(idx, { lora_strength: parseFloat(e.target.value) || 0.75 })
                                }
                                className="studio-input col-span-2 h-7 px-2 text-[11px] font-mono"
                              />
                              <input
                                type="text"
                                value={ch.lora_trigger}
                                onChange={(e) => handleUpdateChar(idx, { lora_trigger: e.target.value })}
                                placeholder="触发词"
                                className="studio-input col-span-2 h-7 px-2 text-[11px] font-mono"
                              />
                            </div>
                          </div>
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              {/* Locations */}
              <div className="space-y-3 pt-3 border-t border-studio-border">
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-1.5 text-xs font-semibold text-studio-text">
                    <MapPin className="w-4 h-4 studio-accent-text" />
                    <span>固定场景设定 ({locations.length})</span>
                  </div>
                  <button
                    type="button"
                    onClick={handleAddLocation}
                    className="h-7 px-2.5 rounded-lg studio-soft-indigo-btn text-xs font-medium flex items-center gap-1"
                  >
                    <Plus className="w-3.5 h-3.5" />
                    <span>新增场景</span>
                  </button>
                </div>

                <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
                  {locations.map((loc, idx) => (
                    <div
                      key={`${loc.id}_${idx}`}
                      className="rounded-xl bg-studio-surface/75 border border-studio-border p-3 space-y-2"
                    >
                      <div className="flex items-center gap-2">
                        <input
                          type="text"
                          value={loc.name}
                          onChange={(e) =>
                            setLocations((prev) =>
                              prev.map((l, i) => (i === idx ? { ...l, name: e.target.value } : l)),
                            )
                          }
                          className="studio-input flex-1 h-7 px-2 text-xs font-semibold"
                          placeholder="场景名称"
                        />
                        <input
                          type="text"
                          value={loc.time_of_day}
                          onChange={(e) =>
                            setLocations((prev) =>
                              prev.map((l, i) => (i === idx ? { ...l, time_of_day: e.target.value } : l)),
                            )
                          }
                          className="studio-input w-24 h-7 px-2 text-[11px]"
                          placeholder="时段 (dusk)"
                        />
                        <button
                          type="button"
                          onClick={() => setLocations((prev) => prev.filter((_, i) => i !== idx))}
                          className="w-7 h-7 rounded hover:bg-rose-500/15 text-studio-muted hover:text-rose-400 flex items-center justify-center"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      </div>
                      <input
                        type="text"
                        value={loc.lighting}
                        onChange={(e) =>
                          setLocations((prev) =>
                            prev.map((l, i) => (i === idx ? { ...l, lighting: e.target.value } : l)),
                          )
                        }
                        className="studio-input w-full h-7 px-2 text-[11px]"
                        placeholder="光影氛围 (lighting)"
                      />
                      <input
                        type="text"
                        value={loc.architecture_and_props}
                        onChange={(e) =>
                          setLocations((prev) =>
                            prev.map((l, i) =>
                              i === idx ? { ...l, architecture_and_props: e.target.value } : l,
                            ),
                          )
                        }
                        className="studio-input w-full h-7 px-2 text-[11px]"
                        placeholder="建筑结构与道具 (architecture_and_props)"
                      />
                    </div>
                  ))}
                </div>
              </div>
            </div>
          ) : tab === 'style' ? (
            <div className="space-y-4">
              <div>
                <label className="text-[11px] font-semibold text-studio-secondary block mb-2">
                  漫画风格预设（14 套内置风格）
                </label>
                <div className="grid grid-cols-2 sm:grid-cols-3 gap-2">
                  {styles.map((st) => {
                    const active = stylePreset === st.id;
                    return (
                      <button
                        key={st.id}
                        type="button"
                        onClick={() => {
                          setStylePreset(st.id);
                          if (st.color_mode) setColorMode(st.color_mode);
                          if (st.reading_direction) setReadingDir(st.reading_direction);
                          if (st.text_orientation) setTextOrient(st.text_orientation);
                          if (st.art_style) setArtStyle(st.art_style);
                        }}
                        className={`p-2.5 rounded-xl border text-left transition ${
                          active
                            ? 'studio-badge-indigo ring-1 ring-indigo-500/30'
                            : 'bg-studio-surface/70 border-studio-border hover:bg-studio-surface'
                        }`}
                      >
                        <div className="flex items-center justify-between gap-1">
                          <span className="text-xs font-semibold text-studio-text truncate">{st.name}</span>
                          {active && <Check className="w-3.5 h-3.5 shrink-0" />}
                        </div>
                        <div className="text-[10px] font-mono text-studio-muted mt-1">{st.id}</div>
                      </button>
                    );
                  })}
                </div>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
                <div>
                  <label className="text-[11px] font-semibold text-studio-secondary block mb-1">色彩模式</label>
                  <select
                    value={colorMode}
                    onChange={(e) => setColorMode(e.target.value)}
                    className="studio-select w-full h-9 px-2.5 text-xs"
                  >
                    <option value="monochrome">黑白网点 (monochrome)</option>
                    <option value="full_color">全彩精绘 (full_color)</option>
                    <option value="watercolor">水彩淡彩 (watercolor)</option>
                    <option value="duotone">双色专印 (duotone)</option>
                    <option value="ink_wash">水墨古风 (ink_wash)</option>
                    <option value="color_to_screentone">彩绘转网点 (color_to_screentone)</option>
                  </select>
                </div>
                <div>
                  <label className="text-[11px] font-semibold text-studio-secondary block mb-1">阅读方向</label>
                  <select
                    value={readingDir}
                    onChange={(e) => setReadingDir(e.target.value)}
                    className="studio-select w-full h-9 px-2.5 text-xs"
                  >
                    <option value="rtl">日漫右向左 (RTL)</option>
                    <option value="ltr">国漫/欧美左向右 (LTR)</option>
                  </select>
                </div>
                <div>
                  <label className="text-[11px] font-semibold text-studio-secondary block mb-1">对白排版方向</label>
                  <select
                    value={textOrient}
                    onChange={(e) => setTextOrient(e.target.value)}
                    className="studio-select w-full h-9 px-2.5 text-xs"
                  >
                    <option value="vertical">竖排 (vertical)</option>
                    <option value="horizontal">横排 (horizontal)</option>
                  </select>
                </div>
              </div>

              <div>
                <label className="text-[11px] font-semibold text-studio-secondary block mb-1">
                  自定义画风描述 (art_style)
                </label>
                <textarea
                  rows={2}
                  value={artStyle}
                  onChange={(e) => setArtStyle(e.target.value)}
                  className="studio-input w-full p-2.5 text-xs"
                />
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                <div>
                  <label className="text-[11px] font-semibold text-studio-secondary block mb-1">
                    全局附加正向词 (extra_positive)
                  </label>
                  <input
                    type="text"
                    value={extraPositive}
                    onChange={(e) => setExtraPositive(e.target.value)}
                    className="studio-input w-full h-9 px-2.5 text-xs"
                  />
                </div>
                <div>
                  <label className="text-[11px] font-semibold text-studio-secondary block mb-1">
                    全局附加负向词 (extra_negative)
                  </label>
                  <input
                    type="text"
                    value={extraNegative}
                    onChange={(e) => setExtraNegative(e.target.value)}
                    className="studio-input w-full h-9 px-2.5 text-xs"
                  />
                </div>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-4 rounded-xl bg-studio-surface/75 border border-studio-border p-3.5">
                <label className="flex items-center justify-between text-xs cursor-pointer">
                  <div>
                    <div className="font-semibold text-studio-text">主体破框张力 (enable_pop_out)</div>
                    <div className="text-[10.5px] text-studio-muted">高潮冲击格允许主角肢体或特效突破格框</div>
                  </div>
                  <input
                    type="checkbox"
                    checked={enablePopOut}
                    onChange={(e) => setEnablePopOut(e.target.checked)}
                    className="w-4 h-4 accent-indigo-500"
                  />
                </label>
                <div>
                  <div className="flex items-center justify-between text-xs mb-1">
                    <span className="font-semibold text-studio-text">彩漫背景景深虚化 (bg_focus_strength)</span>
                    <span className="font-mono studio-accent-text">{bgFocusStrength.toFixed(2)}</span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={1}
                    step={0.05}
                    value={bgFocusStrength}
                    onChange={(e) => setBgFocusStrength(parseFloat(e.target.value))}
                    className="studio-range w-full"
                  />
                </div>
              </div>
            </div>
          ) : (
            <div className="space-y-4">
              {/* Engine Provider & Architecture */}
              <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
                <div>
                  <label className="text-[11px] font-semibold text-studio-secondary block mb-1">默认生图后端</label>
                  <select
                    data-testid="project-settings-provider"
                    value={genDefaults.provider}
                    onChange={(e) => handleSwitchProvider(e.target.value as ProviderId)}
                    className="studio-select w-full h-9 px-2.5 text-xs"
                  >
                    <option value="comfyui">本地 ComfyUI</option>
                    <option value="external_api">外部生图 API (Gemini / OpenAI 兼容)</option>
                  </select>
                </div>

                {genDefaults.provider === 'external_api' && (
                  <>
                    <div>
                      <label className="text-[11px] font-semibold text-studio-secondary block mb-1">
                        接口类型 (API Type)
                      </label>
                      <select
                        value={genDefaults.api_type || 'nano_banana'}
                        onChange={(e) => {
                          const nextType = e.target.value as 'nano_banana' | 'openai_compat';
                          const list =
                            nextType === 'openai_compat'
                              ? backends?.external_api.openai_models || []
                              : backends?.external_api.nano_banana_models || [];
                          setGenDefaults((prev) => ({
                            ...prev,
                            api_type: nextType,
                            model:
                              list[0]?.id ||
                              (nextType === 'openai_compat' ? 'gpt-image-1' : 'gemini-3.1-flash-image'),
                          }));
                        }}
                        className="studio-select w-full h-9 px-2.5 text-xs"
                      >
                        <option value="nano_banana">Gemini / Nano Banana API</option>
                        <option value="openai_compat">OpenAI 兼容生图 API</option>
                      </select>
                    </div>
                    <div>
                      <label className="text-[11px] font-semibold text-studio-secondary block mb-1">
                        生图模型 (Model)
                      </label>
                      <select
                        value={genDefaults.model}
                        onChange={(e) => setGenDefaults((prev) => ({ ...prev, model: e.target.value }))}
                        className="studio-select w-full h-9 px-2.5 text-xs font-mono"
                      >
                        {genDefaults.model &&
                          !(
                            genDefaults.api_type === 'openai_compat'
                              ? backends?.external_api.openai_models || []
                              : backends?.external_api.nano_banana_models || []
                          ).some((m) => m.id === genDefaults.model) && (
                            <option value={genDefaults.model}>{genDefaults.model}</option>
                          )}
                        {(genDefaults.api_type === 'openai_compat'
                          ? backends?.external_api.openai_models || [{ id: 'gpt-image-1', label: 'OpenAI GPT-Image-1' }]
                          : backends?.external_api.nano_banana_models || [{ id: 'gemini-3.1-flash-image', label: 'Nano Banana 2 (gemini-3.1-flash-image)' }]
                        ).map((m) => (
                          <option key={m.id} value={m.id}>
                            {m.label}
                          </option>
                        ))}
                      </select>
                    </div>
                  </>
                )}

                {genDefaults.provider === 'comfyui' && (
                  <>
                    <div>
                      <label className="text-[11px] font-semibold text-studio-secondary block mb-1">
                        ComfyUI 模型架构
                      </label>
                      <select
                        data-testid="project-settings-architecture"
                        value={genDefaults.architecture}
                        onChange={(e) => handleSwitchArchitecture(e.target.value as ComfyArchitecture)}
                        className="studio-select w-full h-9 px-2.5 text-xs"
                      >
                        <option value="moss_image">MOSS-Image (长文本/多主体/CharRef)</option>
                        <option value="anima">Anima DiT (主力日漫)</option>
                        <option value="sdxl">SDXL / Illustrious</option>
                        <option value="flux">Flux</option>
                        <option value="custom">Custom</option>
                      </select>
                    </div>
                    <div>
                      <label className="text-[11px] font-semibold text-studio-secondary block mb-1">
                        主模型 (UNET / Checkpoint)
                      </label>
                      {availableModels.length > 0 ? (
                        <select
                          value={genDefaults.model}
                          onChange={(e) => setGenDefaults((prev) => ({ ...prev, model: e.target.value }))}
                          className="studio-select w-full h-9 px-2.5 text-xs font-mono"
                        >
                          {!availableModels.includes(genDefaults.model) && (
                            <option value={genDefaults.model}>{genDefaults.model}</option>
                          )}
                          {availableModels.map((m) => (
                            <option key={m} value={m}>
                              {m}
                            </option>
                          ))}
                        </select>
                      ) : (
                        <input
                          type="text"
                          value={genDefaults.model}
                          onChange={(e) => setGenDefaults((prev) => ({ ...prev, model: e.target.value }))}
                          className="studio-input w-full h-9 px-2.5 text-xs font-mono"
                        />
                      )}
                    </div>
                  </>
                )}
              </div>

              {/* External API Config Panel */}
              {genDefaults.provider === 'external_api' && (
                <div className="rounded-xl bg-studio-surface/75 border border-studio-border p-4 space-y-3">
                  <div className="text-xs font-semibold text-studio-text">外部生图 API 连接配置</div>
                  <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
                    {(genDefaults.api_type || 'nano_banana') === 'nano_banana' && (
                      <div>
                        <label className="text-[11px] text-studio-secondary block mb-1">接口协议 (Protocol)</label>
                        <select
                          value={genDefaults.protocol || 'interactions'}
                          onChange={(e) => setGenDefaults((prev) => ({ ...prev, protocol: e.target.value }))}
                          className="studio-select w-full h-8 px-2 text-xs"
                        >
                          <option value="interactions">Gemini Interactions API</option>
                          <option value="generate_content">Gemini GenerateContent</option>
                          <option value="vertex_ai">Vertex AI</option>
                          <option value="openai_compat">OpenAI 兼容网关</option>
                        </select>
                      </div>
                    )}
                    <div className={(genDefaults.api_type || 'nano_banana') === 'nano_banana' ? '' : 'md:col-span-2'}>
                      <label className="text-[11px] text-studio-secondary block mb-1">Base URL</label>
                      <input
                        type="text"
                        value={genDefaults.base_url || ''}
                        onChange={(e) => setGenDefaults((prev) => ({ ...prev, base_url: e.target.value }))}
                        placeholder="留空使用官方默认地址"
                        className="studio-input w-full h-8 px-2.5 text-xs font-mono"
                      />
                    </div>
                    <div>
                      <label className="text-[11px] text-studio-secondary block mb-1">API Key</label>
                      <input
                        type="password"
                        value={genDefaults.api_key || ''}
                        onChange={(e) => setGenDefaults((prev) => ({ ...prev, api_key: e.target.value }))}
                        placeholder="留空读取环境变量"
                        className="studio-input w-full h-8 px-2.5 text-xs font-mono"
                      />
                    </div>
                  </div>
                </div>
              )}

              {/* Sampling parameters */}
              {genDefaults.provider === 'comfyui' && (
              <div className="grid grid-cols-2 sm:grid-cols-5 gap-2.5">
                <div>
                  <label className="text-[11px] text-studio-secondary block mb-1">Steps</label>
                  <input
                    type="number"
                    min={1}
                    max={100}
                    value={genDefaults.steps}
                    onChange={(e) =>
                      setGenDefaults((prev) => ({ ...prev, steps: parseInt(e.target.value, 10) || 28 }))
                    }
                    className="studio-input w-full h-8 px-2 text-xs font-mono"
                  />
                </div>
                <div>
                  <label className="text-[11px] text-studio-secondary block mb-1">CFG</label>
                  <input
                    type="number"
                    step={0.1}
                    min={0.5}
                    max={20}
                    value={genDefaults.cfg}
                    onChange={(e) =>
                      setGenDefaults((prev) => ({ ...prev, cfg: parseFloat(e.target.value) || 3.0 }))
                    }
                    className="studio-input w-full h-8 px-2 text-xs font-mono"
                  />
                </div>
                <div>
                  <label className="text-[11px] text-studio-secondary block mb-1">Sampler</label>
                  <input
                    type="text"
                    value={genDefaults.sampler_name}
                    onChange={(e) => setGenDefaults((prev) => ({ ...prev, sampler_name: e.target.value }))}
                    className="studio-input w-full h-8 px-2 text-xs font-mono"
                  />
                </div>
                <div>
                  <label className="text-[11px] text-studio-secondary block mb-1">Scheduler</label>
                  <input
                    type="text"
                    value={genDefaults.scheduler}
                    onChange={(e) => setGenDefaults((prev) => ({ ...prev, scheduler: e.target.value }))}
                    className="studio-input w-full h-8 px-2 text-xs font-mono"
                  />
                </div>
                <div>
                  <label className="text-[11px] text-studio-secondary block mb-1">AuraFlow Shift</label>
                  <input
                    type="number"
                    step={0.5}
                    value={genDefaults.flow_shift ?? ''}
                    onChange={(e) =>
                      setGenDefaults((prev) => ({
                        ...prev,
                        flow_shift: e.target.value === '' ? null : parseFloat(e.target.value),
                      }))
                    }
                    placeholder="5.0"
                    className="studio-input w-full h-8 px-2 text-xs font-mono"
                  />
                </div>
              </div>
              )}

              {/* MOSS-Image Consistency Panel */}
              {genDefaults.provider === 'comfyui' && genDefaults.architecture === 'moss_image' && (
                <div className="rounded-xl bg-indigo-500/8 border border-indigo-500/25 p-4 space-y-3">
                  <div className="flex items-center gap-2 text-xs font-semibold text-studio-text">
                    <Sliders className="w-4 h-4 studio-accent-text" />
                    <span>MOSS-Image 角色一致性与空间隔离控制（ComfyUI v0.49+ 原生内核）</span>
                  </div>

                  <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
                    <div>
                      <label className="text-[11px] text-studio-secondary block mb-1">CharRef 参考 LoRA</label>
                      {mossLoras.length > 0 ? (
                        <select
                          value={genDefaults.moss_charref_lora}
                          onChange={(e) =>
                            setGenDefaults((prev) => ({ ...prev, moss_charref_lora: e.target.value }))
                          }
                          className="studio-select w-full h-8 px-2 text-xs font-mono"
                        >
                          <option value="">（不启用 CharRef LoRA）</option>
                          {!mossLoras.some((l) => l.name === genDefaults.moss_charref_lora) &&
                            genDefaults.moss_charref_lora && (
                              <option value={genDefaults.moss_charref_lora}>
                                {genDefaults.moss_charref_lora}
                              </option>
                            )}
                          {mossLoras.map((l) => (
                            <option key={l.name} value={l.name}>
                              {l.name}
                            </option>
                          ))}
                        </select>
                      ) : (
                        <input
                          type="text"
                          value={genDefaults.moss_charref_lora}
                          onChange={(e) =>
                            setGenDefaults((prev) => ({ ...prev, moss_charref_lora: e.target.value }))
                          }
                          className="studio-input w-full h-8 px-2 text-xs font-mono"
                        />
                      )}
                    </div>
                    <div>
                      <div className="flex justify-between text-[11px] text-studio-secondary mb-1">
                        <span>CharRef LoRA 权重</span>
                        <span className="font-mono studio-accent-text">
                          {genDefaults.moss_charref_strength.toFixed(2)}
                        </span>
                      </div>
                      <input
                        type="range"
                        min={0.3}
                        max={1.3}
                        step={0.05}
                        value={genDefaults.moss_charref_strength}
                        onChange={(e) =>
                          setGenDefaults((prev) => ({
                            ...prev,
                            moss_charref_strength: parseFloat(e.target.value),
                          }))
                        }
                        className="studio-range w-full"
                      />
                    </div>
                    <div>
                      <div className="flex justify-between text-[11px] text-studio-secondary mb-1">
                        <span>参考图视觉注意力 (image_strength)</span>
                        <span className="font-mono studio-accent-text">
                          {genDefaults.moss_image_strength.toFixed(2)}
                        </span>
                      </div>
                      <input
                        type="range"
                        min={0.6}
                        max={1.8}
                        step={0.05}
                        value={genDefaults.moss_image_strength}
                        onChange={(e) =>
                          setGenDefaults((prev) => ({
                            ...prev,
                            moss_image_strength: parseFloat(e.target.value),
                          }))
                        }
                        className="studio-range w-full"
                      />
                    </div>
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5 text-xs pt-1">
                    <label className="flex items-center justify-between bg-studio-panel/70 border border-studio-border rounded-lg px-3 py-2 cursor-pointer">
                      <span>原生 JSON/BBox 多主体空间隔离</span>
                      <input
                        type="checkbox"
                        checked={genDefaults.moss_use_json_layout}
                        onChange={(e) =>
                          setGenDefaults((prev) => ({ ...prev, moss_use_json_layout: e.target.checked }))
                        }
                        className="w-4 h-4 accent-indigo-500"
                      />
                    </label>
                    <label className="flex items-center justify-between bg-studio-panel/70 border border-studio-border rounded-lg px-3 py-2 cursor-pointer">
                      <span>三/四面图按景别自动单视角裁切</span>
                      <input
                        type="checkbox"
                        checked={genDefaults.moss_charref_crop_single_view}
                        onChange={(e) =>
                          setGenDefaults((prev) => ({
                            ...prev,
                            moss_charref_crop_single_view: e.target.checked,
                          }))
                        }
                        className="w-4 h-4 accent-indigo-500"
                      />
                    </label>
                    <label className="flex items-center justify-between bg-studio-panel/70 border border-studio-border rounded-lg px-3 py-2 cursor-pointer">
                      <span>KV-Cache 隔离参考加速 (ref_kv)</span>
                      <input
                        type="checkbox"
                        checked={genDefaults.moss_kv_cache}
                        onChange={(e) =>
                          setGenDefaults((prev) => ({ ...prev, moss_kv_cache: e.target.checked }))
                        }
                        className="w-4 h-4 accent-indigo-500"
                      />
                    </label>
                    <div className="flex items-center justify-between bg-studio-panel/70 border border-studio-border rounded-lg px-3 py-2">
                      <span>负向 Skip-Layer 跳过层</span>
                      <input
                        type="number"
                        value={genDefaults.moss_skip_neg_layer ?? ''}
                        onChange={(e) =>
                          setGenDefaults((prev) => ({
                            ...prev,
                            moss_skip_neg_layer: e.target.value === '' ? null : parseInt(e.target.value, 10),
                          }))
                        }
                        className="studio-input w-16 h-6 px-2 text-xs font-mono"
                      />
                    </div>
                    <label className="flex items-center justify-between bg-studio-panel/70 border border-studio-border rounded-lg px-3 py-2 cursor-pointer sm:col-span-2">
                      <span>低显存模式（CLIP 卸载至 CPU）</span>
                      <input
                        type="checkbox"
                        data-testid="project-settings-moss-low-vram"
                        checked={genDefaults.clip_device === 'cpu'}
                        onChange={(e) =>
                          setGenDefaults((prev) => ({
                            ...prev,
                            clip_device: e.target.checked ? 'cpu' : 'default',
                          }))
                        }
                        className="w-4 h-4 accent-indigo-500"
                      />
                    </label>
                  </div>
                </div>
              )}

              {/* Project-wide BiRefNet Background-Only De-detailing Defaults */}
              {genDefaults.provider === 'comfyui' && (
                <div
                  data-testid="project-settings-bg-dedetail-section"
                  className="rounded-xl bg-studio-surface/75 border border-studio-border p-4 space-y-3"
                >
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex items-center gap-2 text-xs font-semibold text-studio-text">
                      <ShieldCheck className="w-4 h-4 text-emerald-500" />
                      <span>仅背景降细节（BiRefNet 角色前景保护）</span>
                    </div>
                    <label className="flex items-center gap-2 text-xs text-studio-secondary cursor-pointer">
                      <span>生图后默认自动开启</span>
                      <input
                        type="checkbox"
                        data-testid="project-settings-bg-dedetail-enabled"
                        checked={Boolean(genDefaults.bg_dedetail_enabled)}
                        onChange={(e) =>
                          setGenDefaults((prev) => ({
                            ...prev,
                            bg_dedetail_enabled: e.target.checked,
                          }))
                        }
                        className="w-4 h-4 accent-indigo-500 rounded"
                      />
                    </label>
                  </div>
                  <p className="text-[11px] text-studio-muted leading-relaxed">
                    使用本地 ComfyUI BiRefNet 扣出角色并释放显存后，仅对背景区域执行去 AI 感降细节重绘，人物发丝/五官/服饰 100% 像素级无损合回（仅在 MOSS-Image 生效，BiRefNet 缺失时安全保留原图）。
                  </p>

                  <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
                    <div>
                      <div className="flex justify-between text-[11px] text-studio-secondary mb-1">
                        <span>背景重绘幅度 (Denoise)</span>
                        <span className="font-mono studio-accent-text">
                          {(genDefaults.bg_dedetail_denoise ?? 0.68).toFixed(2)}
                        </span>
                      </div>
                      <input
                        type="range"
                        min={0.3}
                        max={0.85}
                        step={0.01}
                        value={genDefaults.bg_dedetail_denoise ?? 0.68}
                        onChange={(e) =>
                          setGenDefaults((prev) => ({
                            ...prev,
                            bg_dedetail_denoise: parseFloat(e.target.value),
                          }))
                        }
                        className="studio-range w-full"
                      />
                    </div>
                    <div>
                      <div className="flex justify-between text-[11px] text-studio-secondary mb-1">
                        <span>Detail Tweaker 负权重</span>
                        <span className="font-mono studio-accent-text">
                          {(genDefaults.bg_dedetail_tweaker_strength ?? -0.95).toFixed(2)}
                        </span>
                      </div>
                      <input
                        type="range"
                        min={-1.5}
                        max={0}
                        step={0.05}
                        value={genDefaults.bg_dedetail_tweaker_strength ?? -0.95}
                        onChange={(e) =>
                          setGenDefaults((prev) => ({
                            ...prev,
                            bg_dedetail_tweaker_strength: parseFloat(e.target.value),
                          }))
                        }
                        className="studio-range w-full"
                      />
                    </div>
                    <div>
                      <div className="flex justify-between text-[11px] text-studio-secondary mb-1">
                        <span>背景手绘 LoRA 强度</span>
                        <span className="font-mono studio-accent-text">
                          {(genDefaults.bg_dedetail_style_strength ?? 0.5).toFixed(2)}
                        </span>
                      </div>
                      <input
                        type="range"
                        min={0}
                        max={1}
                        step={0.05}
                        value={genDefaults.bg_dedetail_style_strength ?? 0.5}
                        onChange={(e) =>
                          setGenDefaults((prev) => ({
                            ...prev,
                            bg_dedetail_style_strength: parseFloat(e.target.value),
                          }))
                        }
                        className="studio-range w-full"
                      />
                    </div>
                  </div>

                  <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
                    <div>
                      <label className="text-[10.5px] text-studio-muted block mb-1">
                        Detail Tweaker LoRA 路径（不存在时自动安全忽略）
                      </label>
                      <input
                        type="text"
                        value={genDefaults.bg_dedetail_tweaker_lora ?? ''}
                        onChange={(e) =>
                          setGenDefaults((prev) => ({
                            ...prev,
                            bg_dedetail_tweaker_lora: e.target.value,
                          }))
                        }
                        className="studio-input w-full h-7 px-2 text-[11px] font-mono"
                      />
                    </div>
                    <div>
                      <label className="text-[10.5px] text-studio-muted block mb-1">
                        背景手绘风格 LoRA 路径（不存在时自动安全忽略）
                      </label>
                      <input
                        type="text"
                        value={genDefaults.bg_dedetail_style_lora ?? ''}
                        onChange={(e) =>
                          setGenDefaults((prev) => ({
                            ...prev,
                            bg_dedetail_style_lora: e.target.value,
                          }))
                        }
                        className="studio-input w-full h-7 px-2 text-[11px] font-mono"
                      />
                    </div>
                  </div>
                </div>
              )}

              {/* Project-wide LoRAs */}
              {genDefaults.provider === 'comfyui' && (
                <div className="rounded-xl bg-studio-surface/75 border border-studio-border p-3.5 space-y-2.5">
                  <div className="text-xs font-semibold text-studio-text">项目默认画风 LoRA 叠层</div>
                  <div className="flex gap-2">
                    <select
                      value={loraToAdd}
                      onChange={(e) => setLoraToAdd(e.target.value)}
                      className="studio-select flex-1 h-8 px-2 text-xs font-mono"
                    >
                      <option value="">选择要添加到本项目的 LoRA…</option>
                      {availableLoras.map((l) => (
                        <option key={l.name} value={l.name}>
                          {l.name}
                        </option>
                      ))}
                    </select>
                    <button
                      type="button"
                      onClick={handleAddDefaultLora}
                      className="h-8 px-3 rounded-lg studio-soft-indigo-btn text-xs font-medium flex items-center gap-1"
                    >
                      <Plus className="w-3.5 h-3.5" />
                      <span>添加</span>
                    </button>
                  </div>
                  {genDefaults.loras.length > 0 && (
                    <div className="space-y-1.5">
                      {genDefaults.loras.map((l, idx) => (
                        <div
                          key={`${l.name}_${idx}`}
                          className="flex items-center gap-2 bg-studio-panel rounded-lg px-2.5 py-1.5 border border-studio-border text-xs"
                        >
                          <span className="font-mono truncate flex-1">{l.name}</span>
                          <input
                            type="number"
                            step={0.05}
                            min={-1}
                            max={2}
                            value={l.strength}
                            onChange={(e) =>
                              setGenDefaults((prev) => ({
                                ...prev,
                                loras: prev.loras.map((item, i) =>
                                  i === idx ? { ...item, strength: parseFloat(e.target.value) || 0.7 } : item,
                                ),
                              }))
                            }
                            className="studio-input w-16 h-6 px-1.5 text-xs font-mono"
                          />
                          <button
                            type="button"
                            onClick={() =>
                              setGenDefaults((prev) => ({
                                ...prev,
                                loras: prev.loras.filter((_, i) => i !== idx),
                              }))
                            }
                            className="text-studio-muted hover:text-rose-400"
                          >
                            <Trash2 className="w-3.5 h-3.5" />
                          </button>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </div>
          )}

          {errorMsg && <div className="mt-4 studio-error-banner rounded-xl p-3 text-xs">{errorMsg}</div>}
        </div>

        {/* Footer */}
        <div className="h-14 px-5 border-t border-studio-border flex items-center justify-between gap-3 shrink-0 bg-studio-panel">
          {mode === 'edit' ? (
            <label className="flex items-center gap-2 text-xs text-studio-secondary cursor-pointer">
              <input
                type="checkbox"
                checked={recompilePrompts}
                onChange={(e) => setRecompilePrompts(e.target.checked)}
                className="w-4 h-4 accent-indigo-500 rounded"
              />
              <span>保存后按最新人设/画风重编译分镜提示词</span>
            </label>
          ) : (
            <div className="text-[11px] text-studio-muted flex items-center gap-1.5">
              <BookOpen className="w-3.5 h-3.5" />
              <span>创建后可随时分批「续写下几页」，每次自动沿用上述配置</span>
            </div>
          )}

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={onClose}
              className="h-9 px-3.5 rounded-lg bg-studio-surface hover:bg-studio-hover border border-studio-border text-xs font-medium text-studio-secondary"
            >
              取消
            </button>
            <button
              type="button"
              data-testid="project-settings-save-btn"
              disabled={saving || loading}
              onClick={() => void handleSave()}
              className="h-9 px-4 rounded-lg bg-gradient-to-r from-indigo-600 to-violet-600 hover:from-indigo-500 hover:to-violet-500 disabled:opacity-50 text-white text-xs font-semibold flex items-center gap-1.5 shadow-sm"
            >
              {saving ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Save className="w-3.5 h-3.5" />}
              <span>{mode === 'create' ? '创建漫画项目' : '保存项目配置'}</span>
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
