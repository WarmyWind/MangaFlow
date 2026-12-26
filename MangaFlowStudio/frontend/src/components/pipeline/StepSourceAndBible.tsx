import React, { useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowRight,
  BookMarked,
  BookOpen,
  ChevronDown,
  ChevronRight,
  FileText,
  FolderPlus,
  Image as ImageIcon,
  Info,
  Layers,
  Loader2,
  MapPin,
  Maximize2,
  Paintbrush,
  Plus,
  RefreshCw,
  Save,
  ShieldCheck,
  Sliders,
  Sparkles,
  Trash2,
  Upload,
  Users,
  Wand2,
  X,
} from 'lucide-react';
import { studioApi } from '../../api/client';
import { DriftLintBadge } from '../DriftLintBadge';
import { ProStylePresetsGrid } from '../ProStylePresetsGrid';
import { autoCleanCharacterDriftLocal, lintCharacterDriftLocal } from '../../utils/driftLinter';
import {
  ANIMA_DEFAULTS,
  MOSS_IMAGE_DEFAULTS,
  cleanStyleTitle,
  normalizeProviderId,
  styleVisualMeta,
} from '../../utils/formatters';
import type {
  BackendCapabilities,
  ComfyArchitecture,
  InpaintTarget,
  LoraBinding,
  PipelineStatusPayload,
  ProStylePreset,
  ProjectCharacterConfig,
  ProjectLocationConfig,
  ProviderId,
  StudioMode,
  StylePreset,
  WorkspaceSource,
} from '../../types/studio';

const TIME_OF_DAY_OPTIONS = [
  { id: 'morning', label: '清晨' },
  { id: 'day', label: '白昼' },
  { id: 'afternoon', label: '午后' },
  { id: 'dusk', label: '黄昏' },
  { id: 'evening', label: '傍晚' },
  { id: 'night', label: '夜晚' },
];

// ============================================================================
// STEP 1: 素材导入与项目设定 (Source, Style, Default Engine)
// ============================================================================

function fileBasename(rawPath: string): string {
  const clean = String(rawPath || '').replace(/\\/g, '/').replace(/\/+$/, '');
  const idx = clean.lastIndexOf('/');
  return idx >= 0 ? clean.slice(idx + 1) : clean;
}

interface StepSourceSetupProps {
  status: PipelineStatusPayload;
  studioMode: StudioMode;
  backends: BackendCapabilities | null;
  styles: StylePreset[];
  proPresets?: ProStylePreset[];
  workspaceSources: { novels: WorkspaceSource[]; comics: WorkspaceSource[] };
  onRefresh: () => Promise<void>;
  onRefreshBackends?: () => Promise<void> | void;
  onOpenLoraHub?: (ctx?: { architecture?: string; stylePreset?: string }) => void;
  onNextStep: () => void;
  onCreateNewProject: () => void;
  onToast: (msg: string, kind?: 'info' | 'success' | 'error') => void;
}

export const StepSourceSetup: React.FC<StepSourceSetupProps> = ({
  status,
  studioMode,
  backends,
  styles,
  proPresets = [],
  workspaceSources,
  onRefresh,
  onRefreshBackends,
  onOpenLoraHub,
  onNextStep,
  onCreateNewProject,
  onToast,
}) => {
  const isEasy = studioMode === 'easy';
  const [selectedProPresetId, setSelectedProPresetId] = useState<string>('');
  const [applyingProPresetId, setApplyingProPresetId] = useState<string | null>(null);
  const [easyAdvancedOpen, setEasyAdvancedOpen] = useState<boolean>(false);
  const [title, setTitle] = useState(status.title);
  const [mode, setMode] = useState<'novel2manga' | 'manga2manga'>(
    status.mode === 'manga2manga' ? 'manga2manga' : 'novel2manga',
  );
  const [sourcePath, setSourcePath] = useState(status.source_info.source_path || '');
  const [storyText, setStoryText] = useState(status.source_info.source_story || '');
  const [stylePreset, setStylePreset] = useState(status.style.preset || 'monochrome_seinen');
  const [enablePopOut, setEnablePopOut] = useState(Boolean(status.style.enable_pop_out ?? true));
  const [bgFocus, setBgFocus] = useState(Number(status.style.bg_focus_strength ?? 0.65));

  const [provider, setProvider] = useState<ProviderId>(
    normalizeProviderId(status.generation_defaults.provider, {
      api_key: status.generation_defaults.api_key,
      base_url: status.generation_defaults.base_url,
      model: status.generation_defaults.model,
    }),
  );
  const [architecture, setArchitecture] = useState<ComfyArchitecture>(
    (status.generation_defaults.architecture as ComfyArchitecture) || 'anima',
  );
  const [model, setModel] = useState(status.generation_defaults.model || '');
  const [clipName, setClipName] = useState(status.generation_defaults.clip_name || '');
  const [clipDevice, setClipDevice] = useState<'default' | 'cpu'>(
    status.generation_defaults.clip_device === 'cpu' ? 'cpu' : 'default',
  );
  const [vaeName, setVaeName] = useState(status.generation_defaults.vae_name || '');
  const [samplerName, setSamplerName] = useState(status.generation_defaults.sampler_name || 'er_sde');
  const [scheduler, setScheduler] = useState(status.generation_defaults.scheduler || 'simple');
  const [flowShift, setFlowShift] = useState<number | null>(status.generation_defaults.flow_shift ?? null);
  const [apiType, setApiType] = useState<'nano_banana' | 'openai_compat'>(
    status.generation_defaults.api_type === 'openai_compat' ? 'openai_compat' : 'nano_banana',
  );
  const [apiProtocol, setApiProtocol] = useState(status.generation_defaults.protocol || 'interactions');
  const [apiBaseUrl, setApiBaseUrl] = useState(status.generation_defaults.base_url || '');
  const [apiKey, setApiKey] = useState(status.generation_defaults.api_key || '');
  const [steps, setSteps] = useState(status.generation_defaults.steps || 28);
  const [cfg, setCfg] = useState(status.generation_defaults.cfg || 4.5);
  const [defaultLoras, setDefaultLoras] = useState<LoraBinding[]>(status.generation_defaults.loras || []);
  const [novelMetaLabel, setNovelMetaLabel] = useState<string>('');

  const [saving, setSaving] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [dragOver, setDragOver] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    setTitle(status.title);
    setMode(status.mode === 'manga2manga' ? 'manga2manga' : 'novel2manga');
    setSourcePath(status.source_info.source_path || '');
    setStoryText(status.source_info.source_story || '');
    setStylePreset(status.style.preset || 'monochrome_seinen');
    setEnablePopOut(Boolean(status.style.enable_pop_out ?? true));
    setBgFocus(Number(status.style.bg_focus_strength ?? 0.65));
    setProvider(
      normalizeProviderId(status.generation_defaults.provider, {
        api_key: status.generation_defaults.api_key,
        base_url: status.generation_defaults.base_url,
        model: status.generation_defaults.model,
      }),
    );
    setArchitecture((status.generation_defaults.architecture as ComfyArchitecture) || 'anima');
    setModel(status.generation_defaults.model || '');
    setClipName(status.generation_defaults.clip_name || '');
    setClipDevice(status.generation_defaults.clip_device === 'cpu' ? 'cpu' : 'default');
    setVaeName(status.generation_defaults.vae_name || '');
    setSamplerName(status.generation_defaults.sampler_name || 'er_sde');
    setScheduler(status.generation_defaults.scheduler || 'simple');
    setFlowShift(status.generation_defaults.flow_shift ?? null);
    setApiType(status.generation_defaults.api_type === 'openai_compat' ? 'openai_compat' : 'nano_banana');
    setApiProtocol(status.generation_defaults.protocol || 'interactions');
    setApiBaseUrl(status.generation_defaults.base_url || '');
    setApiKey(status.generation_defaults.api_key || '');
    setSteps(status.generation_defaults.steps || 28);
    setCfg(status.generation_defaults.cfg || 4.5);
    setDefaultLoras(status.generation_defaults.loras || []);
    setNovelMetaLabel('');
  }, [status.project_id]);

  // Keep Step 1 default LoRAs synced whenever LoraHubModal applies a LoRA and refreshes pipeline status
  useEffect(() => {
    setDefaultLoras(status.generation_defaults.loras || []);
  }, [status.generation_defaults.loras]);

  const handleUploadFiles = async (files: FileList | File[]) => {
    if (!files.length) return;
    setUploading(true);
    try {
      const cat = mode === 'manga2manga' ? 'comic' : 'novel';
      const res = await studioApi.uploadFiles(files, cat);
      if (res.files[0]) setSourcePath(res.files[0].path);
      if (res.inspection && 'kind' in res.inspection && res.inspection.kind === 'novel') {
        const loaded = res.inspection.full_text || res.inspection.excerpt || '';
        if (loaded) setStoryText(loaded);
        setNovelMetaLabel(
          `${res.inspection.total_chars.toLocaleString()} 字${res.inspection.chapter_count ? ` · ${res.inspection.chapter_count} 章` : ''}`,
        );
      }
      onToast(`已导入素材：${res.files[0]?.name || '完成'}`, 'success');
    } catch (e) {
      onToast(`导入素材失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
    } finally {
      setUploading(false);
    }
  };

  const handlePickWorkspaceSource = async (ws: WorkspaceSource) => {
    setSourcePath(ws.path);
    try {
      const insp = await studioApi.inspectSource(ws.path, mode === 'manga2manga' ? 'comic' : 'novel');
      if (insp.kind === 'novel') {
        const loaded = insp.full_text || insp.excerpt || '';
        if (loaded) setStoryText(loaded);
        setNovelMetaLabel(
          `${insp.total_chars.toLocaleString()} 字${insp.chapter_count ? ` · ${insp.chapter_count} 章` : ''}`,
        );
      }
      onToast(`已关联工作区素材：${ws.name}`, 'success');
    } catch (e) {
      onToast(`读取失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
    }
  };

  const handleSwitchProvider = (nextProv: ProviderId) => {
    setProvider(nextProv);
    const localModels = backends?.comfyui.models || [];
    if (nextProv === 'comfyui') {
      if (!model || model.startsWith('agy-') || model.startsWith('gemini-') || model.startsWith('gpt-')) {
        setModel(
          architecture === 'moss_image'
            ? MOSS_IMAGE_DEFAULTS.model
            : localModels[0] || ANIMA_DEFAULTS.model,
        );
      }
    } else {
      const list =
        apiType === 'openai_compat'
          ? backends?.external_api.openai_models || []
          : backends?.external_api.nano_banana_models || [];
      setModel(list[0]?.id || (apiType === 'openai_compat' ? 'gpt-image-1' : 'gemini-3.1-flash-image'));
    }
  };

  const handleSwitchArchitecture = (nextArch: ComfyArchitecture) => {
    setArchitecture(nextArch);
    if (nextArch === 'moss_image') {
      setModel(MOSS_IMAGE_DEFAULTS.model);
      setClipName(MOSS_IMAGE_DEFAULTS.clip_name);
      setVaeName(MOSS_IMAGE_DEFAULTS.vae_name);
      setSteps(MOSS_IMAGE_DEFAULTS.steps);
      setCfg(MOSS_IMAGE_DEFAULTS.cfg);
      setSamplerName(MOSS_IMAGE_DEFAULTS.sampler_name);
      setScheduler(MOSS_IMAGE_DEFAULTS.scheduler);
      setFlowShift(MOSS_IMAGE_DEFAULTS.flow_shift);
    } else if (nextArch === 'anima') {
      setModel(ANIMA_DEFAULTS.model);
      setClipName(ANIMA_DEFAULTS.clip_name);
      setVaeName(ANIMA_DEFAULTS.vae_name);
      setSteps(ANIMA_DEFAULTS.steps);
      setCfg(ANIMA_DEFAULTS.cfg);
      setSamplerName(ANIMA_DEFAULTS.sampler_name);
      setScheduler(ANIMA_DEFAULTS.scheduler);
      setFlowShift(null);
    }
  };

  const handleSave = async (goNext: boolean) => {
    setSaving(true);
    try {
      await studioApi.updateProjectConfig(status.project_id, {
        title: title.trim() || status.title,
        mode,
        script: {
          source_path: sourcePath,
          source_story: mode === 'novel2manga' ? storyText : '',
        },
        style: {
          preset: stylePreset,
          enable_pop_out: enablePopOut,
          bg_focus_strength: bgFocus,
        },
        generation_defaults: {
          provider,
          architecture: provider === 'comfyui' ? architecture : provider,
          model,
          clip_name: clipName || undefined,
          clip_device: clipDevice,
          vae_name: vaeName || undefined,
          sampler_name: samplerName,
          scheduler,
          flow_shift: flowShift,
          api_type: apiType,
          protocol: apiProtocol,
          base_url: apiBaseUrl.trim(),
          api_key: apiKey.trim(),
          steps,
          cfg,
          loras: defaultLoras,
        },
      });
      await onRefresh();
      onToast('已保存步骤 1 素材与默认引擎设定', 'success');
      if (goNext) onNextStep();
    } catch (e) {
      onToast(`保存失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
    } finally {
      setSaving(false);
    }
  };

  const wsList = mode === 'manga2manga' ? workspaceSources.comics : workspaceSources.novels;

  const handleApplyProPreset = async (preset: ProStylePreset) => {
    setSelectedProPresetId(preset.id);
    setStylePreset(preset.style_preset);
    setApplyingProPresetId(preset.id);
    try {
      const res = await studioApi.applyProPreset(status.project_id, {
        preset_id: preset.id,
        apply_fonts: true,
      });
      await onRefresh();
      onToast(res.summary || `已应用商业风格预设「${preset.name}」（自动匹配字体与黄金节奏）`, 'success');
    } catch {
      onToast(`已选中商业画风「${preset.name}」，点击保存即可生效`, 'info');
    } finally {
      setApplyingProPresetId(null);
    }
  };

  return (
    <div data-testid="pipeline-step-source" className="grid grid-cols-1 xl:grid-cols-12 gap-4">
      {/* Left 5 Cols: Mode, Title, Dropzone, Inline Script */}
      <div className="xl:col-span-5 space-y-4">
        <div className="rounded-xl bg-studio-panel border border-studio-border p-4 space-y-3.5">
          <div className="flex items-center justify-between gap-2">
            <h3 className="text-xs font-semibold text-studio-text flex items-center gap-1.5">
              <BookOpen className="w-3.5 h-3.5 studio-accent-text" />
              <span>创作模式与素材来源</span>
            </h3>
            <button
              type="button"
              onClick={onCreateNewProject}
              className="h-7 px-2 rounded-md studio-soft-indigo-btn text-[11px] font-medium flex items-center gap-1"
            >
              <FolderPlus className="w-3.5 h-3.5" />
              <span>新建空白分步项目</span>
            </button>
          </div>

          {/* Mode Toggle */}
          <div className="grid grid-cols-2 gap-1.5 bg-studio-surface p-1 rounded-lg border border-studio-border">
            <button
              type="button"
              onClick={() => setMode('novel2manga')}
              className={`h-8 rounded-md text-xs font-medium transition ${
                mode === 'novel2manga'
                  ? 'bg-indigo-600 text-white shadow-sm'
                  : 'text-studio-secondary hover:text-studio-text'
              }`}
            >
              小说 → 分步漫改
            </button>
            <button
              type="button"
              onClick={() => setMode('manga2manga')}
              className={`h-8 rounded-md text-xs font-medium transition ${
                mode === 'manga2manga'
                  ? 'bg-indigo-600 text-white shadow-sm'
                  : 'text-studio-secondary hover:text-studio-text'
              }`}
            >
              漫画 → 重绘 / 上色
            </button>
          </div>

          <div>
            <label className="text-[11px] font-medium text-studio-secondary block mb-1">作品标题</label>
            <input
              type="text"
              value={title}
              onChange={(e) => setTitle(e.target.value)}
              className="studio-input w-full h-8 px-2.5 text-xs"
            />
          </div>

          {/* Drag-and-Drop Source Dropzone */}
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDragOver(true);
            }}
            onDragLeave={() => setDragOver(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragOver(false);
              if (e.dataTransfer.files?.length) void handleUploadFiles(e.dataTransfer.files);
            }}
            onClick={() => fileInputRef.current?.click()}
            className={`rounded-xl border-2 border-dashed p-4 text-center cursor-pointer transition ${
              dragOver
                ? 'border-indigo-500 bg-indigo-500/10'
                : 'border-studio-borderStrong bg-studio-surface/60 hover:border-indigo-500/60'
            }`}
          >
            <input
              ref={fileInputRef}
              type="file"
              multiple={mode === 'manga2manga'}
              accept={mode === 'manga2manga' ? '.pdf,.mobi,.cbz,.epub,image/*' : '.txt,.md,.docx'}
              className="hidden"
              onChange={(e) => e.target.files && void handleUploadFiles(e.target.files)}
            />
            <div className="flex flex-col items-center gap-1.5">
              {uploading ? (
                <Loader2 className="w-5 h-5 studio-accent-text animate-spin" />
              ) : (
                <Upload className="w-5 h-5 studio-accent-text" />
              )}
              <div className="text-xs font-medium text-studio-text">
                {mode === 'manga2manga' ? '拖放或点击导入参考漫画 (PDF/MOBI/CBZ/图片)' : '拖放或点击导入小说文件 (.txt / .md)'}
              </div>
              {sourcePath && (
                <div
                  title={sourcePath}
                  className="text-[11px] font-medium studio-accent-text truncate max-w-full px-2"
                >
                  已绑定：{fileBasename(sourcePath)}
                </div>
              )}
            </div>
          </div>

          {/* Workspace Quick-Pick Chips */}
          {wsList.length > 0 && (
            <div className="space-y-1.5">
              <div className="text-[10.5px] text-studio-muted">工作区快速导入：</div>
              <div className="flex flex-wrap gap-1.5">
                {wsList.slice(0, 6).map((ws) => (
                  <button
                    key={ws.path}
                    type="button"
                    onClick={() => void handlePickWorkspaceSource(ws)}
                    className="px-2 py-1 rounded-md bg-studio-surface hover:bg-studio-hover border border-studio-border text-[11px] text-studio-secondary hover:text-studio-text flex items-center gap-1 transition"
                  >
                    <FileText className="w-3 h-3 studio-accent-text" />
                    <span className="truncate max-w-[160px]">{ws.name}</span>
                  </button>
                ))}
              </div>
            </div>
          )}

          {/* Inline Script Editor */}
          <div className="space-y-1">
            <div className="flex items-center justify-between text-[11px]">
              <span className="font-medium text-studio-secondary">
                {mode === 'manga2manga' ? '重绘说明 / 备注（可选）' : '剧本 / 小说正文'}
              </span>
              <span className="font-mono text-studio-muted">
                {novelMetaLabel || `${storyText.length.toLocaleString()} 字`}
              </span>
            </div>
            <textarea
              rows={8}
              data-testid="pipeline-source-story-textarea"
              value={storyText}
              onChange={(e) => setStoryText(e.target.value)}
              placeholder="在此粘贴或编辑小说/剧本正文，下一步将自动从中提取角色与场景设定…"
              className="studio-input w-full p-2.5 text-xs leading-relaxed resize-y"
            />
          </div>
        </div>
      </div>

      {/* Right 7 Cols: Pro Style Preset Cards + (Easy: Collapsible Advanced / Pro: Full 14 Styles + Engine) */}
      <div className="xl:col-span-7 space-y-4">
        {/* Curated Commercial Pro Style Presets (1-Click Beginner-to-Pro Hero!) */}
        <div className="rounded-xl bg-studio-panel border border-studio-border p-4 space-y-3">
          <div className="flex items-center justify-between gap-2 flex-wrap">
            <div>
              <h3 className="text-xs font-semibold text-studio-text flex items-center gap-1.5">
                <Sparkles className="w-3.5 h-3.5 studio-accent-text" />
                <span>一键商业漫画画风预设（自动配字体、清晰度与分镜节奏）</span>
              </h3>
              <p className="text-[10.5px] text-studio-muted mt-0.5">
                无需研究 CFG / 采样器 / LoRA 权重，选一套最契合你故事的风格即可直接开画！
              </p>
            </div>
            <span className="px-2 py-0.5 rounded-full qa-pill-green text-[10px] font-semibold">
              小白推荐
            </span>
          </div>

          <ProStylePresetsGrid
            presets={proPresets}
            selectedPresetId={selectedProPresetId || undefined}
            selectedStyleId={stylePreset}
            applyingId={applyingProPresetId}
            compact={true}
            onSelectPreset={(pr) => void handleApplyProPreset(pr)}
          />

          {isEasy && (
            <div className="pt-2 border-t border-studio-border flex items-center justify-between gap-2 flex-wrap">
              <button
                type="button"
                data-testid="step1-easy-advanced-toggle"
                onClick={() => setEasyAdvancedOpen((v) => !v)}
                className="h-8 px-2.5 rounded-lg bg-studio-surface hover:bg-studio-hover border border-studio-border text-[11.5px] font-medium text-studio-secondary hover:text-studio-text flex items-center gap-1.5 transition"
              >
                <Sliders className="w-3.5 h-3.5 studio-accent-text" />
                <span>高级参数（全部 14 种细分画风 / 底层引擎 / LoRA）</span>
                {easyAdvancedOpen ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronRight className="w-3.5 h-3.5" />}
              </button>

              <div className="flex items-center gap-2">
                <button
                  type="button"
                  disabled={saving}
                  onClick={() => void handleSave(false)}
                  className="h-9 px-3.5 rounded-lg bg-studio-surface hover:bg-studio-hover border border-studio-border text-xs font-medium text-studio-text flex items-center gap-1.5"
                >
                  <Save className="w-3.5 h-3.5" />
                  <span>保存</span>
                </button>
                <button
                  type="button"
                  data-testid="pipeline-source-save-next-btn"
                  disabled={saving}
                  onClick={() => void handleSave(true)}
                  className="h-9 px-4 rounded-lg bg-gradient-to-r from-emerald-600 to-indigo-600 hover:from-emerald-500 hover:to-indigo-500 text-white text-xs font-semibold flex items-center gap-1.5 shadow-sm"
                >
                  {saving ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <ArrowRight className="w-3.5 h-3.5" />}
                  <span>保存并确认角色（抗漂移体检）</span>
                </button>
              </div>
            </div>
          )}
        </div>

        {(!isEasy || easyAdvancedOpen) && (
          <>
        <div className="rounded-xl bg-studio-panel border border-studio-border p-4 space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-xs font-semibold text-studio-text flex items-center gap-1.5">
              <Sparkles className="w-3.5 h-3.5 studio-accent-text" />
              <span>漫画画风预设 ({styles.length || 14} 种)</span>
            </h3>
            <div className="flex items-center gap-4 text-[11px]">
              <label
                title="技术参数: enable_pop_out"
                className="flex items-center gap-1.5 cursor-pointer text-studio-secondary"
              >
                <input
                  type="checkbox"
                  checked={enablePopOut}
                  onChange={(e) => setEnablePopOut(e.target.checked)}
                  className="accent-indigo-500"
                />
                <span>主体破框张力</span>
              </label>
              <div title="技术参数: bg_focus_strength" className="flex items-center gap-1.5 text-studio-secondary">
                <span>景深虚化</span>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.05}
                  value={bgFocus}
                  onChange={(e) => setBgFocus(parseFloat(e.target.value))}
                  className="studio-range w-16"
                />
                <span className="font-mono studio-accent-text w-7">{bgFocus.toFixed(2)}</span>
              </div>
            </div>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-4 gap-2">
            {styles.map((st) => {
              const active = st.id === stylePreset;
              const vis = styleVisualMeta(st);
              return (
                <button
                  key={st.id}
                  type="button"
                  title={st.name}
                  onClick={() => setStylePreset(st.id)}
                  className={`p-2 rounded-lg border text-left transition ${
                    active
                      ? 'studio-badge-indigo ring-1 ring-indigo-500/35'
                      : 'bg-studio-surface/70 hover:bg-studio-surface border-studio-border'
                  }`}
                >
                  <div className="flex items-center justify-between gap-1 mb-1">
                    <div className="flex items-center gap-0.5">
                      {vis.swatches.map((hex, i) => (
                        <span
                          key={i}
                          className="w-2.5 h-2.5 rounded-full border border-black/20"
                          style={{ backgroundColor: hex }}
                        />
                      ))}
                    </div>
                    <span className={`px-1.5 py-0.5 rounded text-[9.5px] font-medium ${vis.badgeClass}`}>
                      {vis.label}
                    </span>
                  </div>
                  <div className="text-[11px] font-medium text-studio-text leading-snug line-clamp-2">
                    {cleanStyleTitle(st)}
                  </div>
                </button>
              );
            })}
          </div>
        </div>

        {/* Default Image Engine Config */}
        <div className="rounded-xl bg-studio-panel border border-studio-border p-4 space-y-3">
          <h3 className="text-xs font-semibold text-studio-text flex items-center gap-1.5">
            <Layers className="w-3.5 h-3.5 studio-accent-text" />
            <span>默认生图引擎与参数</span>
          </h3>
          <div className="grid grid-cols-2 gap-1.5 bg-studio-surface p-1 rounded-lg border border-studio-border">
            {(
              [
                { id: 'comfyui', label: '本地 ComfyUI' },
                { id: 'external_api', label: '外部生图 API' },
              ] as { id: ProviderId; label: string }[]
            ).map((p) => (
              <button
                key={p.id}
                type="button"
                data-testid={`step1-provider-${p.id}`}
                onClick={() => handleSwitchProvider(p.id)}
                className={`h-8 rounded-md text-xs font-medium transition ${
                  provider === p.id
                    ? 'bg-indigo-600 text-white shadow-sm'
                    : 'text-studio-secondary hover:text-studio-text'
                }`}
              >
                {p.label}
              </button>
            ))}
          </div>

          {provider === 'comfyui' && (
            <div className="space-y-3">
              {backends && !backends.comfyui.online && (
                <div
                  data-testid="step1-comfy-offline-banner"
                  className="p-2.5 rounded-lg studio-badge-amber text-xs flex items-center justify-between gap-2 flex-wrap"
                >
                  <div className="flex items-center gap-1.5 font-medium">
                    <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
                    <span>ComfyUI 当前未连接 — 可先启动本地 ComfyUI，或一键切换至「外部生图 API」</span>
                  </div>
                  <div className="flex items-center gap-1.5 shrink-0">
                    {onRefreshBackends && (
                      <button
                        type="button"
                        onClick={() => void onRefreshBackends()}
                        className="h-6 px-2 rounded bg-studio-panel border border-studio-border text-studio-text text-[11px] font-medium flex items-center gap-1 hover:bg-studio-hover"
                      >
                        <RefreshCw className="w-3 h-3" />
                        <span>重新检测</span>
                      </button>
                    )}
                    <button
                      type="button"
                      onClick={() => handleSwitchProvider('external_api')}
                      className="h-6 px-2 rounded bg-indigo-600 text-white text-[11px] font-medium hover:bg-indigo-500"
                    >
                      切换至外部 API
                    </button>
                  </div>
                </div>
              )}
              <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                <div>
                  <label className="text-[11px] text-studio-muted block mb-1">ComfyUI 架构</label>
                  <select
                    data-testid="step1-architecture-select"
                    value={architecture}
                    onChange={(e) => handleSwitchArchitecture(e.target.value as ComfyArchitecture)}
                    className="studio-select w-full h-8 px-2 text-xs"
                  >
                    {(
                      backends?.comfyui.architectures || [
                        { id: 'anima', label: 'Anima (UNET)' },
                        { id: 'moss_image', label: 'MOSS-Image' },
                        { id: 'sdxl', label: 'SDXL' },
                        { id: 'flux', label: 'Flux' },
                        { id: 'custom', label: 'Custom' },
                      ]
                    ).map((a) => (
                      <option key={a.id} value={a.id}>
                        {a.label}
                      </option>
                    ))}
                  </select>
                </div>
                <div>
                  <label className="text-[11px] text-studio-muted block mb-1">主模型</label>
                  <select
                    data-testid="step1-model-select"
                    value={model}
                    onChange={(e) => setModel(e.target.value)}
                    className="studio-select w-full h-8 px-2 text-xs font-mono"
                  >
                    {model && !backends?.comfyui.models.includes(model) && <option value={model}>{model}</option>}
                    {(backends?.comfyui.models || ['oneObsessionBranch_matureAnimaV1.safetensors']).map((m) => (
                      <option key={m} value={m}>
                        {m}
                      </option>
                    ))}
                  </select>
                </div>
                <div>
                  <label className="text-[11px] text-studio-muted block mb-1">默认步数 Steps</label>
                  <input
                    type="number"
                    value={steps}
                    onChange={(e) => setSteps(parseInt(e.target.value, 10) || 28)}
                    className="studio-input w-full h-8 px-2.5 text-xs font-mono"
                  />
                </div>
                <div>
                  <label className="text-[11px] text-studio-muted block mb-1">默认引导 CFG</label>
                  <input
                    type="number"
                    step={0.5}
                    value={cfg}
                    onChange={(e) => setCfg(parseFloat(e.target.value) || 4.5)}
                    className="studio-input w-full h-8 px-2.5 text-xs font-mono"
                  />
                </div>
              </div>
              {architecture === 'moss_image' && (
                <div className="rounded-lg bg-studio-surface/75 border border-studio-border px-3 py-2 flex items-center justify-between gap-2 flex-wrap text-[11px]">
                  <span className="font-mono text-studio-secondary truncate">
                    CLIP: {clipName || MOSS_IMAGE_DEFAULTS.clip_name} · VAE: {vaeName || MOSS_IMAGE_DEFAULTS.vae_name} · shift={flowShift ?? 5.0}
                  </span>
                  <label className="flex items-center gap-1.5 cursor-pointer text-studio-text shrink-0">
                    <input
                      type="checkbox"
                      data-testid="step1-moss-low-vram"
                      checked={clipDevice === 'cpu'}
                      onChange={(e) => setClipDevice(e.target.checked ? 'cpu' : 'default')}
                      className="accent-indigo-500"
                    />
                    <span>低显存模式（CLIP 卸载至 CPU）</span>
                  </label>
                </div>
              )}

              {/* Project Default LoRAs + LoRA Hub Launcher */}
              <div className="rounded-lg bg-studio-surface/75 border border-studio-border p-2.5 space-y-2">
                <div className="flex items-center justify-between gap-2 flex-wrap">
                  <span className="text-[11px] font-semibold text-studio-secondary">
                    项目默认 LoRA 栈 ({defaultLoras.length})
                  </span>
                  {onOpenLoraHub && (
                    <button
                      type="button"
                      data-testid="step1-open-lora-hub-btn"
                      onClick={() => onOpenLoraHub({ architecture, stylePreset })}
                      className="h-7 px-2.5 rounded-md studio-soft-indigo-btn text-[11px] font-medium flex items-center gap-1"
                    >
                      <Sparkles className="w-3.5 h-3.5" />
                      <span>推荐 / 下载 LoRA</span>
                    </button>
                  )}
                </div>
                {defaultLoras.length === 0 ? (
                  <div className="text-[11px] text-studio-muted">
                    尚未挂载项目默认 LoRA — 点击「推荐 / 下载 LoRA」按当前画风智能挑选并一键下载。
                  </div>
                ) : (
                  <div className="space-y-1.5">
                    {defaultLoras.map((lora, idx) => (
                      <div
                        key={`${lora.name}-${idx}`}
                        className="rounded-md bg-studio-panel border border-studio-border px-2.5 py-1.5 flex items-center gap-2 text-[11px]"
                      >
                        <input
                          type="checkbox"
                          checked={lora.enabled !== false}
                          onChange={(e) =>
                            setDefaultLoras((prev) =>
                              prev.map((item, i) => (i === idx ? { ...item, enabled: e.target.checked } : item)),
                            )
                          }
                          className="accent-indigo-500 rounded shrink-0"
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
                            setDefaultLoras((prev) =>
                              prev.map((item, i) =>
                                i === idx ? { ...item, strength: parseFloat(e.target.value) || 0 } : item,
                              ),
                            )
                          }
                          className="studio-input w-16 h-6 px-1.5 text-[11px] font-mono text-right shrink-0"
                          title="LoRA 权重"
                        />
                        <button
                          type="button"
                          onClick={() => setDefaultLoras((prev) => prev.filter((_, i) => i !== idx))}
                          className="text-studio-muted hover:text-rose-500 transition shrink-0"
                          title="移除该默认 LoRA"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </div>
          )}

          {provider === 'external_api' && (
            <div
              data-testid="pipeline-source-api-panel"
              className="rounded-xl bg-studio-surface/80 border border-studio-border p-3 space-y-2.5"
            >
              <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                <div>
                  <label className="text-[11px] text-studio-muted block mb-1">接口类型 (API Type)</label>
                  <select
                    value={apiType}
                    onChange={(e) => {
                      const nextType = e.target.value as 'nano_banana' | 'openai_compat';
                      setApiType(nextType);
                      const list =
                        nextType === 'openai_compat'
                          ? backends?.external_api.openai_models || []
                          : backends?.external_api.nano_banana_models || [];
                      setModel(list[0]?.id || (nextType === 'openai_compat' ? 'gpt-image-1' : 'gemini-3.1-flash-image'));
                    }}
                    className="studio-select w-full h-8 px-2 text-xs"
                  >
                    <option value="nano_banana">Gemini / Nano Banana API</option>
                    <option value="openai_compat">OpenAI 兼容生图 API</option>
                  </select>
                </div>
                <div>
                  <label className="text-[11px] text-studio-muted block mb-1">云端生图模型 (Model)</label>
                  <select
                    value={model}
                    onChange={(e) => setModel(e.target.value)}
                    className="studio-select w-full h-8 px-2 text-xs font-mono"
                  >
                    {(apiType === 'openai_compat'
                      ? backends?.external_api.openai_models || [{ id: 'gpt-image-1', label: 'OpenAI GPT-Image-1' }]
                      : backends?.external_api.nano_banana_models || [{ id: 'gemini-3.1-flash-image', label: 'Nano Banana 2 (gemini-3.1-flash-image)' }]
                    ).map((m) => (
                      <option key={m.id} value={m.id}>
                        {m.label}
                      </option>
                    ))}
                  </select>
                </div>
              </div>
              {apiType === 'nano_banana' && (
                <div>
                  <label className="text-[11px] text-studio-muted block mb-1">接口协议 (Protocol)</label>
                  <select
                    value={apiProtocol}
                    onChange={(e) => setApiProtocol(e.target.value)}
                    className="studio-select w-full h-8 px-2 text-xs"
                  >
                    <option value="interactions">Gemini Interactions API</option>
                    <option value="generate_content">Gemini GenerateContent</option>
                    <option value="vertex_ai">Vertex AI</option>
                    <option value="openai_compat">OpenAI 兼容网关</option>
                  </select>
                </div>
              )}
              <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                <div>
                  <label className="text-[11px] text-studio-muted block mb-1">Base URL</label>
                  <input
                    type="text"
                    value={apiBaseUrl}
                    onChange={(e) => setApiBaseUrl(e.target.value)}
                    placeholder="留空使用官方默认地址"
                    className="studio-input w-full h-8 px-2.5 text-xs font-mono"
                  />
                </div>
                <div>
                  <label className="text-[11px] text-studio-muted block mb-1">API Key</label>
                  <input
                    type="password"
                    value={apiKey}
                    onChange={(e) => setApiKey(e.target.value)}
                    placeholder="留空自动读取环境变量"
                    className="studio-input w-full h-8 px-2.5 text-xs font-mono"
                  />
                </div>
              </div>
            </div>
          )}

          {/* Action Footer */}
          {!isEasy && (
            <div className="pt-2 border-t border-studio-border flex items-center justify-end gap-2">
              <button
                type="button"
                disabled={saving}
                onClick={() => void handleSave(false)}
                className="h-9 px-3.5 rounded-lg bg-studio-surface hover:bg-studio-hover border border-studio-border text-xs font-medium text-studio-text flex items-center gap-1.5"
              >
                <Save className="w-3.5 h-3.5" />
                <span>保存设定</span>
              </button>
              <button
                type="button"
                data-testid="pipeline-source-save-next-btn"
                disabled={saving}
                onClick={() => void handleSave(true)}
                className="h-9 px-4 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-semibold flex items-center gap-1.5 shadow-sm"
              >
                {saving ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <ArrowRight className="w-3.5 h-3.5" />}
                <span>保存并进入设定集</span>
              </button>
            </div>
          )}
        </div>
          </>
        )}
      </div>
    </div>
  );
};

// ============================================================================
// STEP 2: 角色与场景设定集 (Extract, Edit Slots, Generate/Upload/Inpaint Refs)
// ============================================================================

interface StepBibleStudioProps {
  status: PipelineStatusPayload;
  studioMode: StudioMode;
  backends: BackendCapabilities | null;
  onRefresh: () => Promise<void>;
  onOpenInpaintTarget: (t: InpaintTarget) => void;
  onOpenLoraHub?: (ctx?: { architecture?: string; stylePreset?: string }) => void;
  onOpenCharacterTemplates?: (selectTemplateId?: string) => void;
  onNextStep: () => void;
  onToast: (msg: string, kind?: 'info' | 'success' | 'error') => void;
}

export const StepBibleStudio: React.FC<StepBibleStudioProps> = ({
  status,
  studioMode,
  backends,
  onRefresh,
  onOpenInpaintTarget,
  onOpenLoraHub,
  onOpenCharacterTemplates,
  onNextStep,
  onToast,
}) => {
  const isEasy = studioMode === 'easy';
  const [characters, setCharacters] = useState<ProjectCharacterConfig[]>(status.characters);
  const [locations, setLocations] = useState<ProjectLocationConfig[]>(status.locations);
  const [busyKey, setBusyKey] = useState<string>('');
  const [offlineExtractNotice, setOfflineExtractNotice] = useState(false);
  const [previewRef, setPreviewRef] = useState<{
    kind: 'character_ref' | 'location_ref';
    targetId: string;
    title: string;
    subtitle: string;
    imageUrl: string;
  } | null>(null);

  useEffect(() => {
    if (!previewRef) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setPreviewRef(null);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [previewRef]);

  useEffect(() => {
    setCharacters(
      status.characters.map((ch) => {
        const raw = ch as ProjectCharacterConfig & { gender_token?: string };
        const normGender = (raw.gender_tag || raw.gender_token || '1girl').trim().toLowerCase();
        return { ...ch, gender_tag: normGender || '1girl' };
      }),
    );
    setLocations(status.locations);
  }, [status.characters, status.locations]);

  const handleExtractBible = async () => {
    setBusyKey('extract');
    try {
      await studioApi.pipelineExtractBible(status.project_id, { planner_mode: 'auto', overwrite: false });
      await onRefresh();
      setOfflineExtractNotice(true);
      onToast('已从剧本提取角色与场景设定，请核对人名与外貌描述！', 'success');
    } catch (e) {
      onToast(`提取失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
    } finally {
      setBusyKey('');
    }
  };

  const handleSaveBible = async () => {
    setBusyKey('save');
    try {
      await studioApi.updateProjectConfig(status.project_id, { characters, locations });
      await onRefresh();
      onToast('已保存角色与场景设定集', 'success');
    } catch (e) {
      onToast(`保存失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
    } finally {
      setBusyKey('');
    }
  };

  const handleGenerateRef = async (targetType: 'all' | 'character' | 'location', targetId?: string) => {
    if (status.generation_defaults.provider === 'comfyui' && backends && !backends.comfyui.online) {
      onToast('ComfyUI 当前未连接：请先启动 ComfyUI，或在步骤 1 切换至「外部生图 API」继续绘制设定图。', 'error');
      return;
    }
    const key = `gen:${targetType}:${targetId || 'all'}`;
    setBusyKey(key);
    try {
      // Save edits first so prompt compiler sees latest slots!
      await studioApi.updateProjectConfig(status.project_id, { characters, locations });
      const res = await studioApi.pipelineGenerateRefs(status.project_id, {
        target_type: targetType,
        target_id: targetId,
      });
      await onRefresh();
      onToast(`已成功绘制 ${res.generated.length} 张设定参考图`, 'success');
    } catch (e) {
      onToast(`绘制设定图失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
    } finally {
      setBusyKey('');
    }
  };

  const handleUploadCharRef = async (charId: string, file: File | null) => {
    if (!file) return;
    setBusyKey(`up:char:${charId}`);
    try {
      await studioApi.uploadCharacterRef(status.project_id, charId, file);
      await onRefresh();
      onToast('角色参考图已上传绑定', 'success');
    } catch (e) {
      onToast(`上传失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
    } finally {
      setBusyKey('');
    }
  };

  const handleUploadLocRef = async (locId: string, file: File | null) => {
    if (!file) return;
    setBusyKey(`up:loc:${locId}`);
    try {
      await studioApi.uploadLocationRef(status.project_id, locId, file);
      await onRefresh();
      onToast('场景参考图已上传绑定', 'success');
    } catch (e) {
      onToast(`上传失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
    } finally {
      setBusyKey('');
    }
  };

  const handleSaveCharAsTemplate = async (ch: ProjectCharacterConfig) => {
    setBusyKey(`tpl:${ch.id}`);
    try {
      await studioApi.createCharacterTemplate({
        from_project_id: status.project_id,
        from_character_id: ch.id,
        name: ch.name,
        role_summary: ch.role_summary,
        gender_tag: ch.gender_tag,
        age_appearance: ch.age_appearance,
        slots: ch.slots,
        lora_name: ch.lora_name,
        lora_strength: ch.lora_strength,
        lora_trigger: ch.lora_trigger,
      });
      onToast('已保存为人设模板，可随时跨项目复用', 'success');
    } catch (e) {
      onToast(`保存人设模板失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
    } finally {
      setBusyKey('');
    }
  };

  const addCharacter = () => {
    const n = characters.length + 1;
    setCharacters((prev) => [
      ...prev,
      {
        id: `char_${Date.now().toString(36).slice(-4)}`,
        name: `新角色 ${n}`,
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

  const addLocation = () => {
    const n = locations.length + 1;
    setLocations((prev) => [
      ...prev,
      {
        id: `loc_${Date.now().toString(36).slice(-4)}`,
        name: `新场景 ${n}`,
        time_of_day: 'day',
        lighting: '',
        architecture_and_props: '',
        monochrome_translation: '',
        reference_sheet_paths: {},
        ref_url: '',
      },
    ]);
  };

  const handleAutoOptimizeCharDrift = async (ch: ProjectCharacterConfig, idx: number) => {
    setBusyKey(`drift:${ch.id}`);
    try {
      const res = await studioApi.driftLintCharacters({
        character: ch as unknown as Record<string, unknown>,
        apply_clean: false,
      });
      const cleaned = res.cleaned_characters?.[0];
      if (cleaned && cleaned.slots) {
        setCharacters((prev) =>
          prev.map((x, i) => (i === idx ? { ...x, slots: { ...x.slots, ...cleaned.slots } } : x)),
        );
        onToast(`已将「${ch.name}」一键优化为抗漂移稳定设定（记得点击「保存设定集」）`, 'success');
        return;
      }
      const localCleaned = autoCleanCharacterDriftLocal(ch);
      setCharacters((prev) =>
        prev.map((x, i) => (i === idx ? { ...x, slots: localCleaned.slots } : x)),
      );
      onToast(`已将「${ch.name}」一键优化为抗漂移稳定设定（记得点击「保存设定集」）`, 'success');
    } catch {
      const localCleaned = autoCleanCharacterDriftLocal(ch);
      setCharacters((prev) =>
        prev.map((x, i) => (i === idx ? { ...x, slots: localCleaned.slots } : x)),
      );
      onToast(`已将「${ch.name}」一键优化为抗漂移稳定设定（记得点击「保存设定集」）`, 'success');
    } finally {
      setBusyKey('');
    }
  };

  const handleAutoOptimizeAllDrift = async () => {
    setBusyKey('drift:all');
    try {
      const res = await studioApi.driftLintCharacters({
        characters: characters as unknown as Record<string, unknown>[],
        apply_clean: false,
      });
      if (res.cleaned_characters && res.cleaned_characters.length === characters.length) {
        setCharacters((prev) =>
          prev.map((x, i) => ({
            ...x,
            slots: { ...x.slots, ...(res.cleaned_characters[i]?.slots || {}) },
          })),
        );
      } else {
        setCharacters((prev) =>
          prev.map((x) => ({ ...x, slots: autoCleanCharacterDriftLocal(x).slots })),
        );
      }
      onToast('已将全部角色一键优化为抗漂移稳定设定！请点击「保存设定集」持久化。', 'success');
    } catch {
      setCharacters((prev) =>
        prev.map((x) => ({ ...x, slots: autoCleanCharacterDriftLocal(x).slots })),
      );
      onToast('已将全部角色一键优化为抗漂移稳定设定！', 'success');
    } finally {
      setBusyKey('');
    }
  };

  const totalCastDriftWarnings = characters.reduce(
    (acc, ch) => acc + lintCharacterDriftLocal(ch).length,
    0,
  );

  return (
    <div data-testid="pipeline-step-bible" className="space-y-4">
      {/* Action Bar */}
      <div className="rounded-xl bg-studio-panel border border-studio-border p-3 flex items-center justify-between gap-2 flex-wrap">
        <div className="flex items-center gap-2 flex-wrap">
          <button
            type="button"
            data-testid="pipeline-bible-extract-btn"
            disabled={Boolean(busyKey)}
            onClick={() => void handleExtractBible()}
            className="h-8 px-3 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-medium flex items-center gap-1.5 shadow-sm disabled:opacity-50"
          >
            {busyKey === 'extract' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Wand2 className="w-3.5 h-3.5" />}
            <span>自动提取角色与场景</span>
          </button>
          <button
            type="button"
            onClick={addCharacter}
            className="h-8 px-2.5 rounded-lg bg-studio-surface hover:bg-studio-hover border border-studio-border text-xs font-medium text-studio-text flex items-center gap-1"
          >
            <Plus className="w-3.5 h-3.5" />
            <span>新增角色</span>
          </button>
          <button
            type="button"
            onClick={addLocation}
            className="h-8 px-2.5 rounded-lg bg-studio-surface hover:bg-studio-hover border border-studio-border text-xs font-medium text-studio-text flex items-center gap-1"
          >
            <Plus className="w-3.5 h-3.5" />
            <span>新增场景</span>
          </button>
          <button
            type="button"
            data-testid="pipeline-bible-gen-all-btn"
            disabled={Boolean(busyKey) || (characters.length === 0 && locations.length === 0)}
            onClick={() => void handleGenerateRef('all')}
            className="h-8 px-3 rounded-lg studio-soft-indigo-btn text-xs font-medium flex items-center gap-1.5 disabled:opacity-50"
          >
            {busyKey === 'gen:all:all' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Sparkles className="w-3.5 h-3.5" />}
            <span>一键绘制全部设定图</span>
          </button>
          {onOpenLoraHub && (
            <button
              type="button"
              data-testid="step2-open-lora-hub-btn"
              onClick={() =>
                onOpenLoraHub({
                  architecture: String(status.generation_defaults.architecture || 'moss_image'),
                  stylePreset: String(status.style.preset || ''),
                })
              }
              className="h-8 px-3 rounded-lg bg-studio-surface hover:bg-studio-hover border border-studio-border text-xs font-medium text-studio-text flex items-center gap-1.5"
            >
              <Sparkles className="w-3.5 h-3.5 studio-accent-text" />
              <span>LoRA 推荐与下载</span>
            </button>
          )}
          {onOpenCharacterTemplates && (
            <button
              type="button"
              data-testid="step2-open-char-templates-btn"
              onClick={() => onOpenCharacterTemplates()}
              className="h-8 px-3 rounded-lg studio-soft-indigo-btn text-xs font-medium flex items-center gap-1.5"
            >
              <BookMarked className="w-3.5 h-3.5" />
              <span>人设模板库</span>
            </button>
          )}
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            disabled={Boolean(busyKey)}
            onClick={() => void handleSaveBible()}
            className="h-8 px-3 rounded-lg bg-studio-surface hover:bg-studio-hover border border-studio-border text-xs font-medium text-studio-text flex items-center gap-1"
          >
            {busyKey === 'save' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Save className="w-3.5 h-3.5" />}
            <span>保存设定集</span>
          </button>
          <button
            type="button"
            onClick={onNextStep}
            className="h-8 px-3 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium flex items-center gap-1"
          >
            <span>进入分镜规划</span>
            <ArrowRight className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* Dismissible Offline Extraction Notice (BB-UX-R1-07) */}
      {offlineExtractNotice && (
        <div
          data-testid="bible-offline-notice"
          className="rounded-xl studio-badge-amber px-3.5 py-2.5 text-xs flex items-center justify-between gap-2"
        >
          <div className="flex items-center gap-2 min-w-0">
            <Info className="w-4 h-4 shrink-0" />
            <span>
              当前使用本地规则粗提取设定——请核对人名与外貌特征，或在右上角「AI / MCP」接入大模型精抽。
            </span>
          </div>
          <button
            type="button"
            onClick={() => setOfflineExtractNotice(false)}
            className="p-0.5 rounded hover:bg-black/10 shrink-0"
            title="关闭提示"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      )}

      {/* Characters Section */}
      <div className="space-y-2.5">
        <div className="flex items-center justify-between gap-2 flex-wrap">
          <div className="text-xs font-semibold text-studio-secondary flex items-center gap-1.5">
            <Users className="w-4 h-4 studio-accent-text" />
            <span>角色设定集 ({characters.length})</span>
            {characters.length > 0 && (
              totalCastDriftWarnings === 0 ? (
                <span
                  data-testid="bible-cast-drift-clean"
                  className="px-2 py-0.5 rounded-full qa-pill-green text-[10.5px] font-medium inline-flex items-center gap-1"
                >
                  <ShieldCheck className="w-3 h-3" />
                  <span>全员抗漂移体检通过</span>
                </span>
              ) : (
                <span
                  data-testid="bible-cast-drift-warn"
                  className="px-2 py-0.5 rounded-full studio-badge-amber text-[10.5px] font-semibold inline-flex items-center gap-1"
                >
                  <AlertTriangle className="w-3 h-3" />
                  <span>发现 {totalCastDriftWarnings} 处高漂移风险</span>
                </span>
              )
            )}
          </div>
          {totalCastDriftWarnings > 0 && (
            <button
              type="button"
              data-testid="bible-autoclean-all-btn"
              disabled={Boolean(busyKey)}
              onClick={() => void handleAutoOptimizeAllDrift()}
              className="h-7 px-2.5 rounded-lg bg-amber-600 hover:bg-amber-500 text-white text-[11px] font-semibold flex items-center gap-1 shadow-sm disabled:opacity-50"
            >
              {busyKey === 'drift:all' ? <Loader2 className="w-3 h-3 animate-spin" /> : <Sparkles className="w-3 h-3" />}
              <span>一键优化全部角色防漂移</span>
            </button>
          )}
        </div>
        {characters.length === 0 ? (
          <div className="rounded-xl bg-studio-panel border border-dashed border-studio-borderStrong p-8 text-center text-xs text-studio-muted">
            暂无角色设定 — 点击上方「自动提取角色与场景」从剧本智能生成，或手动点击「+ 新增角色」。
          </div>
        ) : (
          <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
            {characters.map((ch, idx) => {
              const charDriftWarnings = lintCharacterDriftLocal(ch);
              return (
              <div
                key={ch.id}
                className="rounded-xl bg-studio-panel border border-studio-border p-3.5 flex flex-col gap-3"
              >
                {/* Top Full-Width 3-View Turnaround Banner (compact h-36 empty state so Drift-Lint & fields sit above the fold; full 3:2 when image exists!) */}
                <div className="flex flex-col gap-2">
                  <div
                    className={`w-full rounded-lg border border-studio-border overflow-hidden flex items-center justify-center relative group ${
                      ch.ref_url ? 'aspect-[3/2] bg-white cursor-zoom-in' : 'h-36 bg-studio-app'
                    }`}
                    onClick={() => {
                      if (!ch.ref_url) return;
                      setPreviewRef({
                        kind: 'character_ref',
                        targetId: ch.id,
                        title: `角色三视图 · ${ch.name}`,
                        subtitle: [ch.age_appearance, ch.role_summary].filter(Boolean).join(' · '),
                        imageUrl: ch.ref_url,
                      });
                    }}
                    title={ch.ref_url ? '点击查看大图' : undefined}
                  >
                    {ch.ref_url ? (
                      <>
                        <img
                          src={ch.ref_url}
                          alt={ch.name}
                          className="w-full h-full object-contain select-none"
                        />
                        <div className="absolute top-2 right-2 opacity-0 group-hover:opacity-100 transition flex items-center gap-1 px-2 py-1 rounded-md bg-black/65 text-white text-[10.5px] font-medium backdrop-blur-sm pointer-events-none">
                          <Maximize2 className="w-3 h-3" />
                          <span>查看大图</span>
                        </div>
                      </>
                    ) : (
                      <div className="flex flex-col items-center gap-1.5 text-studio-muted">
                        <ImageIcon className="w-7 h-7 opacity-45" />
                        <span className="text-[11px]">未绘制角色三视图（3:2 完整展示）</span>
                      </div>
                    )}
                  </div>

                  {/* Direct Reference Sheet Action Row */}
                  <div className="flex items-center gap-1.5 flex-wrap">
                    <button
                      type="button"
                      disabled={Boolean(busyKey)}
                      onClick={() => void handleGenerateRef('character', ch.id)}
                      className="h-7 px-2.5 rounded-md bg-indigo-600 hover:bg-indigo-500 text-white text-[11px] font-medium flex items-center justify-center gap-1 disabled:opacity-50"
                    >
                      {busyKey === `gen:character:${ch.id}` ? (
                        <Loader2 className="w-3 h-3 animate-spin" />
                      ) : (
                        <Sparkles className="w-3 h-3" />
                      )}
                      <span>绘制三视图</span>
                    </button>
                    <label className="h-7 px-2.5 rounded-md bg-studio-surface hover:bg-studio-hover border border-studio-border text-[11px] text-studio-text flex items-center justify-center gap-1 cursor-pointer">
                      <Upload className="w-3 h-3" />
                      <span>上传替换</span>
                      <input
                        type="file"
                        accept="image/*"
                        className="hidden"
                        onChange={(e) => void handleUploadCharRef(ch.id, e.target.files?.[0] || null)}
                      />
                    </label>
                    <button
                      type="button"
                      data-testid={`step2-save-char-template-${ch.id}`}
                      disabled={Boolean(busyKey)}
                      onClick={() => void handleSaveCharAsTemplate(ch)}
                      title="将该角色的参考图、外貌设定与当前生图模型/LoRA参数保存为可跨项目复用的人设模板"
                      className="h-7 px-2.5 rounded-md bg-studio-surface hover:bg-studio-hover border border-studio-border text-[11px] text-studio-text flex items-center justify-center gap-1 disabled:opacity-50"
                    >
                      {busyKey === `tpl:${ch.id}` ? (
                        <Loader2 className="w-3 h-3 animate-spin" />
                      ) : (
                        <BookMarked className="w-3 h-3 studio-accent-text" />
                      )}
                      <span>存为模板</span>
                    </button>
                    {ch.ref_url && (
                      <>
                        <button
                          type="button"
                          onClick={() =>
                            setPreviewRef({
                              kind: 'character_ref',
                              targetId: ch.id,
                              title: `角色三视图 · ${ch.name}`,
                              subtitle: [ch.age_appearance, ch.role_summary].filter(Boolean).join(' · '),
                              imageUrl: ch.ref_url,
                            })
                          }
                          className="h-7 px-2.5 rounded-md bg-studio-surface hover:bg-studio-hover border border-studio-border text-[11px] text-studio-text flex items-center justify-center gap-1"
                        >
                          <Maximize2 className="w-3 h-3" />
                          <span>大图核验</span>
                        </button>
                        <button
                          type="button"
                          data-testid={`step2-char-inpaint-${ch.id}`}
                          onClick={() =>
                            onOpenInpaintTarget({
                              kind: 'character_ref',
                              projectId: status.project_id,
                              targetId: ch.id,
                              label: `角色设定 · ${ch.name}`,
                              imageUrl: ch.ref_url,
                            })
                          }
                          className="h-7 px-2.5 rounded-md studio-soft-indigo-btn text-[11px] font-medium flex items-center justify-center gap-1 ml-auto"
                        >
                          <Paintbrush className="w-3 h-3" />
                          <span>涂抹局部重绘</span>
                        </button>
                      </>
                    )}
                  </div>
                </div>

                {/* Editable Layered Slots + Character Bible Details */}
                <div className="flex-1 min-w-0 space-y-2">
                  {/* Live Anti-Micro-Drift Linter Badge & 1-Click Optimizer */}
                  <DriftLintBadge
                    warnings={charDriftWarnings}
                    characterId={ch.id}
                    busy={busyKey === `drift:${ch.id}`}
                    onAutoOptimize={() => void handleAutoOptimizeCharDrift(ch, idx)}
                  />

                  <div className="flex items-center gap-2">
                    <input
                      type="text"
                      value={ch.name}
                      onChange={(e) =>
                        setCharacters((prev) => prev.map((x, i) => (i === idx ? { ...x, name: e.target.value } : x)))
                      }
                      className="studio-input flex-1 h-7 px-2 text-xs font-semibold"
                    />
                    <input
                      type="text"
                      placeholder="年龄/外观定位"
                      value={ch.age_appearance || ''}
                      onChange={(e) =>
                        setCharacters((prev) =>
                          prev.map((x, i) => (i === idx ? { ...x, age_appearance: e.target.value } : x)),
                        )
                      }
                      className="studio-input w-40 h-7 px-2 text-[11px]"
                    />
                    <select
                      value={ch.gender_tag}
                      onChange={(e) =>
                        setCharacters((prev) =>
                          prev.map((x, i) => (i === idx ? { ...x, gender_tag: e.target.value } : x)),
                        )
                      }
                      className="studio-select h-7 px-2 text-[11px] w-20"
                    >
                      <option value="1girl">女性</option>
                      <option value="1boy">男性</option>
                      <option value="1person">中性</option>
                      <option value="2girls">多人</option>
                      {!['1girl', '1boy', '1person', '2girls'].includes(ch.gender_tag) && (
                        <option value={ch.gender_tag}>{ch.gender_tag}</option>
                      )}
                    </select>
                    <button
                      type="button"
                      onClick={() => setCharacters((prev) => prev.filter((_, i) => i !== idx))}
                      className="w-7 h-7 rounded hover:bg-studio-surface flex items-center justify-center text-studio-muted hover:text-rose-500"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </div>

                  <div>
                    <label className="text-[10px] text-studio-muted block mb-0.5">角色定位与设定理由</label>
                    <textarea
                      rows={2}
                      placeholder="角色背景、性格气质与原著设定依据..."
                      value={ch.role_summary || ''}
                      onChange={(e) =>
                        setCharacters((prev) =>
                          prev.map((x, i) => (i === idx ? { ...x, role_summary: e.target.value } : x)),
                        )
                      }
                      className="studio-input w-full px-2 py-1 text-[11px] leading-relaxed resize-y"
                    />
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-1.5 text-[11px]">
                    {(
                      [
                        { k: 'head', label: '头部与发型' },
                        { k: 'upper', label: '上装特征' },
                        { k: 'lower', label: '下装与鞋履' },
                        { k: 'signature_anchor', label: '标志性锚点' },
                        ...(isEasy
                          ? []
                          : [
                              { k: 'canonical_palette' as const, label: '标准配色板' },
                              { k: 'monochrome_translation' as const, label: '黑白网点转译' },
                            ]),
                      ] as const
                    ).map((slot) => (
                      <div key={slot.k}>
                        <label className="text-[10px] text-studio-muted block mb-0.5">{slot.label}</label>
                        <input
                          type="text"
                          value={ch.slots[slot.k] || ''}
                          onChange={(e) =>
                            setCharacters((prev) =>
                              prev.map((x, i) =>
                                i === idx ? { ...x, slots: { ...x.slots, [slot.k]: e.target.value } } : x,
                              ),
                            )
                          }
                          className="studio-input w-full h-7 px-2 text-[11px]"
                        />
                      </div>
                    ))}
                  </div>

                  {/* Optional Character LoRA Binding (Pro Mode) */}
                  {!isEasy && (
                    <div className="flex items-center gap-1.5 pt-1">
                      <select
                        value={ch.lora_name || ''}
                        onChange={(e) =>
                          setCharacters((prev) =>
                            prev.map((x, i) => (i === idx ? { ...x, lora_name: e.target.value } : x)),
                          )
                        }
                        className="studio-select flex-1 h-7 px-2 text-[11px] font-mono min-w-0"
                      >
                        <option value="">不绑定角色 LoRA</option>
                        {(backends?.comfyui.loras || []).map((l) => (
                          <option key={l.name} value={l.name}>
                            {l.display_name || l.name}
                          </option>
                        ))}
                      </select>
                      <input
                        type="number"
                        step={0.05}
                        value={ch.lora_strength}
                        onChange={(e) =>
                          setCharacters((prev) =>
                            prev.map((x, i) =>
                              i === idx ? { ...x, lora_strength: parseFloat(e.target.value) || 0.75 } : x,
                            ),
                          )
                        }
                        className="studio-input w-[68px] h-7 px-1.5 text-[11px] font-mono text-right"
                        title="LoRA 权重"
                      />
                    </div>
                  )}
                </div>
              </div>
              );
            })}
          </div>
        )}
      </div>

      {/* Locations Section */}
      <div className="space-y-2.5">
        <div className="text-xs font-semibold text-studio-secondary flex items-center gap-1.5">
          <MapPin className="w-4 h-4 studio-accent-text" />
          <span>场景设定集 ({locations.length})</span>
        </div>
        {locations.length === 0 ? (
          <div className="rounded-xl bg-studio-panel border border-dashed border-studio-borderStrong p-8 text-center text-xs text-studio-muted">
            暂无场景设定 — 点击上方「自动提取角色与场景」从剧本推断核心场景，或手动点击「+ 新增场景」。
          </div>
        ) : (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
          {locations.map((loc, idx) => (
            <div
              key={loc.id}
              className="rounded-xl bg-studio-panel border border-studio-border p-3.5 flex flex-col sm:flex-row gap-3.5"
            >
              <div className="w-full sm:w-44 shrink-0 flex flex-col gap-2">
                <div
                  className={`aspect-video rounded-lg bg-studio-app border border-studio-border overflow-hidden flex items-center justify-center relative group ${
                    loc.ref_url ? 'cursor-zoom-in' : ''
                  }`}
                  onClick={() => {
                    if (!loc.ref_url) return;
                    setPreviewRef({
                      kind: 'location_ref',
                      targetId: loc.id,
                      title: `场景设定 · ${loc.name}`,
                      subtitle: loc.lighting || loc.architecture_and_props,
                      imageUrl: loc.ref_url,
                    });
                  }}
                >
                  {loc.ref_url ? (
                    <>
                      <img src={loc.ref_url} alt={loc.name} className="w-full h-full object-contain bg-black/5" />
                      <div className="absolute top-1.5 right-1.5 opacity-0 group-hover:opacity-100 transition px-1.5 py-0.5 rounded bg-black/65 text-white text-[10px] flex items-center gap-1 pointer-events-none">
                        <Maximize2 className="w-2.5 h-2.5" />
                        <span>放大</span>
                      </div>
                    </>
                  ) : (
                    <div className="flex flex-col items-center gap-1 text-studio-muted">
                      <MapPin className="w-5 h-5 opacity-50" />
                      <span className="text-[10px]">未绘制场景图</span>
                    </div>
                  )}
                </div>
                <div className="grid grid-cols-2 gap-1">
                  <button
                    type="button"
                    disabled={Boolean(busyKey)}
                    onClick={() => void handleGenerateRef('location', loc.id)}
                    className="h-7 px-1.5 rounded-md bg-indigo-600 hover:bg-indigo-500 text-white text-[10.5px] font-medium flex items-center justify-center gap-1 disabled:opacity-50"
                  >
                    {busyKey === `gen:location:${loc.id}` ? (
                      <Loader2 className="w-3 h-3 animate-spin" />
                    ) : (
                      <Sparkles className="w-3 h-3" />
                    )}
                    <span>绘制</span>
                  </button>
                  <label className="h-7 px-1.5 rounded-md bg-studio-surface hover:bg-studio-hover border border-studio-border text-[10.5px] text-studio-text flex items-center justify-center gap-1 cursor-pointer">
                    <Upload className="w-3 h-3" />
                    <span>上传</span>
                    <input
                      type="file"
                      accept="image/*"
                      className="hidden"
                      onChange={(e) => void handleUploadLocRef(loc.id, e.target.files?.[0] || null)}
                    />
                  </label>
                </div>
                {loc.ref_url && (
                  <button
                    type="button"
                    data-testid={`step2-loc-inpaint-${loc.id}`}
                    onClick={() =>
                      onOpenInpaintTarget({
                        kind: 'location_ref',
                        projectId: status.project_id,
                        targetId: loc.id,
                        label: `场景设定 · ${loc.name}`,
                        imageUrl: loc.ref_url,
                      })
                    }
                    className="h-7 px-2 rounded-md studio-soft-indigo-btn text-[10.5px] font-medium flex items-center justify-center gap-1"
                  >
                    <Paintbrush className="w-3 h-3" />
                    <span>涂抹局部重绘</span>
                  </button>
                )}
              </div>

              <div className="flex-1 min-w-0 space-y-2">
                <div className="flex items-center gap-2">
                  <input
                    type="text"
                    value={loc.name}
                    onChange={(e) =>
                      setLocations((prev) => prev.map((x, i) => (i === idx ? { ...x, name: e.target.value } : x)))
                    }
                    className="studio-input flex-1 h-7 px-2 text-xs font-semibold"
                  />
                  <select
                    value={loc.time_of_day}
                    onChange={(e) =>
                      setLocations((prev) =>
                        prev.map((x, i) => (i === idx ? { ...x, time_of_day: e.target.value } : x)),
                      )
                    }
                    className="studio-select h-7 px-2 text-[11px]"
                  >
                    {TIME_OF_DAY_OPTIONS.map((t) => (
                      <option key={t.id} value={t.id}>
                        {t.label}
                      </option>
                    ))}
                  </select>
                  <button
                    type="button"
                    onClick={() => setLocations((prev) => prev.filter((_, i) => i !== idx))}
                    className="w-7 h-7 rounded hover:bg-studio-surface flex items-center justify-center text-studio-muted hover:text-rose-500"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                </div>
                <div>
                  <label className="text-[10px] text-studio-muted block mb-0.5">光线氛围</label>
                  <input
                    type="text"
                    value={loc.lighting}
                    onChange={(e) =>
                      setLocations((prev) => prev.map((x, i) => (i === idx ? { ...x, lighting: e.target.value } : x)))
                    }
                    className="studio-input w-full h-7 px-2 text-[11px]"
                  />
                </div>
                <div>
                  <label className="text-[10px] text-studio-muted block mb-0.5">建筑与道具细节</label>
                  <textarea
                    rows={3}
                    value={loc.architecture_and_props}
                    onChange={(e) =>
                      setLocations((prev) =>
                        prev.map((x, i) => (i === idx ? { ...x, architecture_and_props: e.target.value } : x)),
                      )
                    }
                    className="studio-input w-full p-2 text-[11px] leading-relaxed resize-y"
                  />
                </div>
              </div>
            </div>
          ))}
        </div>
        )}
      </div>
      {/* Full-Screen Lightbox Preview Modal for 3-View Turnaround & Location Sheets */}
      {previewRef && (
        <div
          data-testid="step2-ref-lightbox"
          className="fixed inset-0 z-50 bg-black/80 backdrop-blur-sm flex items-center justify-center p-4 sm:p-6"
          onClick={() => setPreviewRef(null)}
        >
          <div
            className="w-full max-w-6xl max-h-[92vh] rounded-2xl bg-studio-panel border border-studio-border shadow-2xl overflow-hidden flex flex-col"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="px-4 py-3 border-b border-studio-border flex items-center justify-between gap-3">
              <div className="min-w-0">
                <div className="text-sm font-semibold text-studio-text truncate">{previewRef.title}</div>
                {previewRef.subtitle && (
                  <div className="text-[11px] text-studio-secondary truncate mt-0.5">{previewRef.subtitle}</div>
                )}
              </div>
              <div className="flex items-center gap-2 shrink-0">
                <button
                  type="button"
                  onClick={() => {
                    const target = previewRef;
                    setPreviewRef(null);
                    onOpenInpaintTarget({
                      kind: target.kind,
                      projectId: status.project_id,
                      targetId: target.targetId,
                      label: target.title,
                      imageUrl: target.imageUrl,
                    });
                  }}
                  className="h-8 px-3 rounded-lg studio-soft-indigo-btn text-xs font-medium flex items-center gap-1.5"
                >
                  <Paintbrush className="w-3.5 h-3.5" />
                  <span>涂抹局部重绘</span>
                </button>
                <button
                  type="button"
                  onClick={() => setPreviewRef(null)}
                  className="w-8 h-8 rounded-lg hover:bg-studio-surface flex items-center justify-center text-studio-secondary hover:text-studio-text"
                  title="关闭 (ESC)"
                >
                  <X className="w-4 h-4" />
                </button>
              </div>
            </div>
            <div className="flex-1 overflow-auto bg-white flex items-center justify-center p-3">
              <img
                src={previewRef.imageUrl}
                alt={previewRef.title}
                className="max-w-full max-h-[78vh] object-contain"
              />
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
