import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Download,
  ExternalLink,
  FolderOpen,
  Globe,
  Image as ImageIcon,
  KeyRound,
  Link2,
  Loader2,
  Maximize2,
  Plus,
  RefreshCw,
  Search,
  Settings2,
  ShieldAlert,
  Sparkles,
  Trash2,
  X,
} from 'lucide-react';
import { studioApi } from '../api/client';
import type {
  LoraCatalogItem,
  LoraDownloadTask,
  LoraHubConfig,
} from '../types/studio';

interface LoraHubModalProps {
  open: boolean;
  architecture: string;
  stylePreset: string;
  styleName?: string;
  activeTargetLabel?: string;
  onClose: () => void;
  onApplyLora: (
    comfyRelPath: string,
    recommendedWeight: number,
    triggerWords: string[],
  ) => Promise<void> | void;
  onRefreshBackends?: () => Promise<void> | void;
  onToast: (msg: string, kind?: 'info' | 'success' | 'error') => void;
}

type HubTab = 'recommend' | 'search' | 'direct';
type ArchFilter = 'moss_image' | 'anima' | 'all';
type CatFilter = 'all' | 'style' | 'character_ref' | 'edit_control' | 'speed';

const CATEGORY_LABELS: Record<string, string> = {
  style: '画风 Style',
  character_ref: '人物一致性',
  edit: '精修编辑',
  control: '姿态/草图控图',
  speed: '高速加速',
};

const QUICK_SEARCH_CHIPS = [
  'MOSS watercolor',
  'MOSS anime',
  'Anima watercolor',
  'hand drawn anime',
  'Ghibli',
  'moss-image anime',
  'moss-image watercolor',
  'anima style',
];

const SUBDIR_PRESETS = [
  'MOSS/Style',
  'MOSS/CharRef',
  'MOSS/Edit',
  'MOSS/Control',
  'Anima/画风',
  'Anima/加速',
];

function formatBytesMb(bytes: number): string {
  if (!bytes || bytes <= 0) return '0.0 MB';
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function archDisplayLabel(arch: string): string {
  const low = (arch || '').toLowerCase();
  if (low === 'moss_image') return 'MOSS-Image';
  if (low === 'anima') return 'Anima DiT';
  if (low === 'sdxl') return 'SDXL';
  if (low === 'flux') return 'Flux';
  if (low === 'all' || !low) return '全部架构';
  return arch;
}

export const LoraHubModal: React.FC<LoraHubModalProps> = ({
  open,
  architecture,
  stylePreset,
  styleName,
  activeTargetLabel,
  onClose,
  onApplyLora,
  onRefreshBackends,
  onToast,
}) => {
  const [activeTab, setActiveTab] = useState<HubTab>('recommend');

  // Config / Settings collapsible bar
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [config, setConfig] = useState<LoraHubConfig | null>(null);
  const [dirInput, setDirInput] = useState('');
  const [civitaiKeyInput, setCivitaiKeyInput] = useState('');
  const [hfTokenInput, setHfTokenInput] = useState('');
  const [savingConfig, setSavingConfig] = useState(false);

  // Tab 1: Curated Recommendations
  const [archFilter, setArchFilter] = useState<ArchFilter>('all');
  const [catFilter, setCatFilter] = useState<CatFilter>('all');
  const [curatedFilterQuery, setCuratedFilterQuery] = useState('');
  const [curatedItems, setCuratedItems] = useState<LoraCatalogItem[]>([]);
  const [loadingCurated, setLoadingCurated] = useState(false);

  // Tab 2: Online Search (Civitai & HuggingFace)
  const [searchSource, setSearchSource] = useState<'civitai' | 'huggingface'>('civitai');
  const [searchArch, setSearchArch] = useState<string>('moss_image');
  const [searchQuery, setSearchQuery] = useState('');
  const [searchItems, setSearchItems] = useState<LoraCatalogItem[]>([]);
  const [searching, setSearching] = useState(false);
  const [searchError, setSearchError] = useState('');
  const [hasSearchedOnce, setHasSearchedOnce] = useState(false);

  // Tab 3: Direct URL Download
  const [directUrl, setDirectUrl] = useState('');
  const [directFilename, setDirectFilename] = useState('');
  const [directSubdir, setDirectSubdir] = useState('MOSS/Style');
  const [directToken, setDirectToken] = useState('');
  const [startingDirect, setStartingDirect] = useState(false);

  // Active & Recent Downloads
  const [downloads, setDownloads] = useState<LoraDownloadTask[]>([]);
  const [applyingId, setApplyingId] = useState<string | null>(null);
  const [startingId, setStartingId] = useState<string | null>(null);
  const [previewItem, setPreviewItem] = useState<LoraCatalogItem | null>(null);
  const [failedPreviewIds, setFailedPreviewIds] = useState<Record<string, boolean>>({});

  const notifiedTaskIdsRef = useRef<Set<string>>(new Set());
  const sourceInitializedRef = useRef(false);

  // Close Preview Lightbox first on Escape without dismissing the entire LoRA Hub modal
  useEffect(() => {
    if (!previewItem) return;
    const onKeyCapture = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        e.stopPropagation();
        setPreviewItem(null);
      }
    };
    window.addEventListener('keydown', onKeyCapture, true);
    return () => window.removeEventListener('keydown', onKeyCapture, true);
  }, [previewItem]);

  // Sync default filters when modal opens
  useEffect(() => {
    if (!open) return;
    const normArch = (architecture || '').toLowerCase();
    if (normArch === 'moss_image' || normArch === 'anima') {
      setArchFilter(normArch);
      setSearchArch(normArch);
      setDirectSubdir(normArch === 'moss_image' ? 'MOSS/Style' : 'Anima/画风');
    } else {
      setArchFilter('all');
      setSearchArch(normArch || 'all');
    }
    sourceInitializedRef.current = false;
  }, [open, architecture]);

  const loadRecommendations = useCallback(
    async (opts?: { arch?: ArchFilter; cat?: CatFilter; q?: string }) => {
      setLoadingCurated(true);
      try {
        const useArch = opts?.arch ?? archFilter;
        const useCat = opts?.cat ?? catFilter;
        const useQ = opts?.q ?? curatedFilterQuery;
        const res = await studioApi.recommendLoras({
          architecture: useArch === 'all' ? '' : useArch,
          style_preset: stylePreset || '',
          category: useCat === 'all' ? '' : useCat,
          q: useQ.trim() || undefined,
        });
        setCuratedItems(res.items || []);
        setConfig(res.config);
        setDirInput(res.config.loras_dir || res.loras_dir || '');
        setDownloads(res.downloads || []);
        if (!sourceInitializedRef.current && res.config?.default_search_source) {
          setSearchSource(res.config.default_search_source);
          sourceInitializedRef.current = true;
        }
        // Mark already-finished historical tasks so we don't fire stale toasts
        for (const t of res.downloads || []) {
          if (t.status === 'done' || t.status === 'error') {
            notifiedTaskIdsRef.current.add(`${t.id}:${t.status}`);
          }
        }
      } catch (e) {
        onToast(`加载 LoRA 推荐列表失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
      } finally {
        setLoadingCurated(false);
      }
    },
    [archFilter, catFilter, curatedFilterQuery, onToast, stylePreset],
  );

  useEffect(() => {
    if (!open) return;
    void loadRecommendations();
  }, [open, archFilter, catFilter, loadRecommendations]);

  // Smooth 1s polling ONLY while modal is open and at least one download is active
  const hasActiveDownloads = useMemo(
    () => downloads.some((d) => d.status === 'queued' || d.status === 'downloading'),
    [downloads],
  );

  useEffect(() => {
    if (!open || !hasActiveDownloads) return;
    let cancelled = false;
    const timer = window.setInterval(() => {
      void studioApi
        .listLoraDownloads()
        .then((res) => {
          if (cancelled) return;
          const list = res.downloads || [];
          setDownloads(list);
          let newlyCompleted = false;
          for (const t of list) {
            const key = `${t.id}:${t.status}`;
            if (t.status === 'done' && !notifiedTaskIdsRef.current.has(key)) {
              notifiedTaskIdsRef.current.add(key);
              newlyCompleted = true;
              onToast(`LoRA 下载完成：${t.filename}（可直接装配）`, 'success');
              // Patch search items immediately if present
              setSearchItems((prev) =>
                prev.map((it) =>
                  it.filename.toLowerCase() === t.filename.toLowerCase()
                    ? { ...it, installed: true, installed_rel_path: t.comfy_rel_path }
                    : it,
                ),
              );
            } else if (t.status === 'error' && !notifiedTaskIdsRef.current.has(key)) {
              notifiedTaskIdsRef.current.add(key);
              onToast(`LoRA 下载失败 (${t.filename}): ${t.error || '未知错误'}`, 'error');
            }
          }
          if (newlyCompleted) {
            void loadRecommendations();
            void onRefreshBackends?.();
          }
        })
        .catch(() => {
          // silent retry next tick
        });
    }, 1000);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [open, hasActiveDownloads, loadRecommendations, onRefreshBackends, onToast]);

  // Map active/recent download tasks by lora_id & lowercase filename for instant card progress rendering
  const taskLookup = useMemo(() => {
    const byId = new Map<string, LoraDownloadTask>();
    const byFile = new Map<string, LoraDownloadTask>();
    for (const t of downloads) {
      if (t.lora_id && !byId.has(t.lora_id)) byId.set(t.lora_id, t);
      const fl = (t.filename || '').toLowerCase();
      if (fl && !byFile.has(fl)) byFile.set(fl, t);
    }
    return { byId, byFile };
  }, [downloads]);

  const findTaskForItem = (item: LoraCatalogItem): LoraDownloadTask | undefined =>
    taskLookup.byId.get(item.id) || taskLookup.byFile.get((item.filename || '').toLowerCase());

  const handleSaveConfig = async (patch: {
    loras_dir?: string;
    civitai_api_key?: string;
    clear_civitai_api_key?: boolean;
    hf_token?: string;
    clear_hf_token?: boolean;
    allow_relaxed_ssl?: boolean;
  }, successMsg: string) => {
    setSavingConfig(true);
    try {
      const updated = await studioApi.updateLoraConfig(patch);
      setConfig(updated);
      setDirInput(updated.loras_dir);
      if (patch.civitai_api_key || patch.clear_civitai_api_key) setCivitaiKeyInput('');
      if (patch.hf_token || patch.clear_hf_token) setHfTokenInput('');
      onToast(successMsg, 'success');
      await loadRecommendations();
    } catch (e) {
      onToast(`保存设置失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
    } finally {
      setSavingConfig(false);
    }
  };

  const handleStartDownload = async (item: LoraCatalogItem) => {
    setStartingId(item.id);
    try {
      const isCurated = !item.id.startsWith('hf:') && !item.id.startsWith('civitai:');
      const task = await studioApi.downloadLora(
        isCurated
          ? { lora_id: item.id }
          : {
              download_url: item.download_url,
              filename: item.filename,
              subdir: item.subdir,
              name: item.name,
              architecture: item.architecture,
            },
      );
      setDownloads((prev) => [task, ...prev.filter((x) => x.id !== task.id)]);
      onToast(`已开始后台下载：${task.filename}`, 'info');
    } catch (e) {
      onToast(`启动下载失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
    } finally {
      setStartingId(null);
    }
  };

  const handleApply = async (item: LoraCatalogItem) => {
    const relPath = item.installed_rel_path || item.expected_rel_path;
    if (!relPath) return;
    setApplyingId(item.id);
    try {
      await onApplyLora(relPath, item.recommended_weight ?? 0.65, item.trigger_words || []);
    } finally {
      setApplyingId(null);
    }
  };

  const handleRunSearch = async (overrideQuery?: string, overrideSource?: 'civitai' | 'huggingface') => {
    const q = (overrideQuery !== undefined ? overrideQuery : searchQuery).trim();
    const src = overrideSource || searchSource;
    setSearching(true);
    setSearchError('');
    setHasSearchedOnce(true);
    try {
      const res = await studioApi.searchLoras({
        q,
        source: src,
        architecture: searchArch === 'all' ? '' : searchArch,
        limit: 12,
      });
      setSearchItems(res.items || []);
    } catch (e) {
      setSearchError(e instanceof Error ? e.message : String(e));
      setSearchItems([]);
    } finally {
      setSearching(false);
    }
  };

  const handleDirectDownload = async () => {
    const url = directUrl.trim();
    if (!url) {
      onToast('请先粘贴 .safetensors 下载链接或 Civitai 模型页地址', 'error');
      return;
    }
    setStartingDirect(true);
    try {
      const isCivitai = url.toLowerCase().includes('civitai.com');
      const task = await studioApi.downloadLora({
        download_url: url,
        filename: directFilename.trim() || undefined,
        subdir: directSubdir.trim() || undefined,
        architecture: architecture || undefined,
        hf_token: !isCivitai && directToken.trim() ? directToken.trim() : undefined,
        civitai_api_key: isCivitai && directToken.trim() ? directToken.trim() : undefined,
      });
      setDownloads((prev) => [task, ...prev.filter((x) => x.id !== task.id)]);
      setDirectUrl('');
      setDirectFilename('');
      onToast(`已开始后台下载：${task.filename} -> ${task.comfy_rel_path}`, 'info');
    } catch (e) {
      onToast(`启动直链下载失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
    } finally {
      setStartingDirect(false);
    }
  };

  // Keep lightbox item synced with latest installed status from curatedItems / searchItems
  const livePreviewItem = useMemo(() => {
    if (!previewItem) return null;
    return (
      curatedItems.find((x) => x.id === previewItem.id) ||
      searchItems.find((x) => x.id === previewItem.id) ||
      previewItem
    );
  }, [previewItem, curatedItems, searchItems]);

  if (!open) return null;

  const targetButtonLabel = activeTargetLabel?.includes('分格')
    ? '装配到当前分格'
    : '装配到当前项目';

  const renderItemCard = (item: LoraCatalogItem) => {
    const task = findTaskForItem(item);
    const isDownloading = task && (task.status === 'queued' || task.status === 'downloading');
    const isTaskError = task && task.status === 'error' && !item.installed;
    const isCivitai = item.source === 'civitai';
    const previewSrc = item.preview_proxy_url || item.preview_url || '';
    const hasPreview = Boolean(previewSrc) && !failedPreviewIds[item.id];

    return (
      <div
        key={item.id}
        data-testid={`lora-card-${item.id}`}
        className="rounded-xl bg-studio-surface/75 border border-studio-border hover:border-studio-borderStrong p-3 flex flex-col justify-between gap-2.5 transition"
      >
        <div className="flex items-start gap-3">
          {/* Visual Style Preview Thumbnail (click to zoom) */}
          {hasPreview ? (
            <button
              type="button"
              data-testid={`lora-preview-thumb-${item.id}`}
              onClick={() => setPreviewItem(item)}
              title="点击放大查看画风示例图"
              className="w-24 sm:w-28 aspect-[4/5] rounded-lg overflow-hidden border border-studio-border bg-studio-app shrink-0 relative group cursor-zoom-in focus:outline-none focus:ring-2 focus:ring-indigo-500/50"
            >
              <img
                src={previewSrc}
                alt={item.title_zh || item.name}
                loading="lazy"
                onError={() => setFailedPreviewIds((prev) => ({ ...prev, [item.id]: true }))}
                className="w-full h-full object-cover group-hover:scale-105 transition-transform duration-300"
              />
              <div className="absolute inset-x-0 bottom-0 bg-gradient-to-t from-black/75 via-black/30 to-transparent px-1.5 py-1 flex items-center justify-end opacity-0 group-hover:opacity-100 transition">
                <span className="text-[10px] font-medium text-white flex items-center gap-0.5">
                  <Maximize2 className="w-2.5 h-2.5" />
                  <span>放大</span>
                </span>
              </div>
            </button>
          ) : (
            <div className="w-24 sm:w-28 aspect-[4/5] rounded-lg border border-dashed border-studio-border bg-studio-panel/70 shrink-0 flex flex-col items-center justify-center gap-1 px-2 text-center text-studio-muted">
              <ImageIcon className="w-5 h-5 opacity-45" />
              <span className="text-[10px] font-mono leading-tight">{archDisplayLabel(item.architecture)}</span>
              <span className="text-[9.5px] opacity-75">暂无示例图</span>
            </div>
          )}

          {/* Metadata & Description */}
          <div className="min-w-0 flex-1 space-y-1.5">
            <div className="flex items-center gap-1.5 flex-wrap">
              {item.is_top_match && (
                <span className="px-1.5 py-0.5 rounded text-[10px] font-semibold studio-badge-emerald">
                  最契合当前画风
                </span>
              )}
              <span
                className={`px-1.5 py-0.5 rounded text-[10px] font-medium ${
                  isCivitai ? 'studio-badge-amber' : 'studio-badge-indigo'
                }`}
              >
                {isCivitai ? 'Civitai' : 'HuggingFace'}
              </span>
              <span className="px-1.5 py-0.5 rounded text-[10px] font-medium studio-badge-neutral">
                {CATEGORY_LABELS[item.category] || item.category}
              </span>
              <span className="text-[10px] font-mono text-studio-muted ml-auto">
                {item.size_mb > 0 ? `${item.size_mb} MB` : 'LoRA'}
              </span>
            </div>

            <div>
              <div className="text-xs font-semibold text-studio-text leading-snug">
                {item.title_zh || item.name}
              </div>
              {item.title_zh && item.title_zh !== item.name && (
                <div className="text-[10.5px] font-mono text-studio-muted truncate" title={item.name}>
                  {item.name}
                </div>
              )}
            </div>

            <p className="text-[11px] text-studio-secondary leading-relaxed line-clamp-3">{item.reason_zh}</p>

            {/* Metadata & Trigger Words */}
            <div className="flex items-center gap-1.5 flex-wrap text-[10px]">
              <span className="px-1.5 py-0.5 rounded bg-studio-panel border border-studio-border font-mono text-studio-secondary">
                {item.base_model}
              </span>
              <span className="px-1.5 py-0.5 rounded bg-studio-panel border border-studio-border font-mono text-studio-secondary">
                推荐权重 {item.recommended_weight.toFixed(2)}
              </span>
              {item.trigger_words && item.trigger_words.length > 0 && (
                <span
                  title={`触发词: ${item.trigger_words.join(', ')}`}
                  className="px-1.5 py-0.5 rounded studio-badge-cyan font-mono truncate max-w-[180px]"
                >
                  触发词: {item.trigger_words.slice(0, 2).join(', ')}
                </span>
              )}
              {item.repo_url && (
                <a
                  href={item.repo_url}
                  target="_blank"
                  rel="noreferrer"
                  className="ml-auto inline-flex items-center gap-0.5 text-studio-muted hover:text-studio-text transition"
                >
                  <span>详情页</span>
                  <ExternalLink className="w-3 h-3" />
                </a>
              )}
            </div>
          </div>
        </div>

        {/* Bottom Action / Progress Bar */}
        <div className="pt-2 border-t border-studio-border space-y-1.5">
          {isDownloading && task ? (
            <div className="space-y-1">
              <div className="flex items-center justify-between text-[10.5px] font-mono">
                <span className="studio-accent-text flex items-center gap-1">
                  <Loader2 className="w-3 h-3 animate-spin" />
                  <span>{task.status === 'queued' ? '排队中…' : `下载中 ${task.progress_pct.toFixed(1)}%`}</span>
                </span>
                <span className="text-studio-muted">
                  {formatBytesMb(task.downloaded_bytes)}
                  {task.total_bytes > 0 ? ` / ${formatBytesMb(task.total_bytes)}` : ''}
                  {task.speed_mbps > 0 ? ` · ${task.speed_mbps.toFixed(1)} MB/s` : ''}
                </span>
              </div>
              <div className="h-1.5 w-full rounded-full bg-studio-panel overflow-hidden">
                <div
                  className="h-full bg-indigo-500 transition-all duration-300"
                  style={{ width: `${Math.max(4, Math.min(100, task.progress_pct || 6))}%` }}
                />
              </div>
            </div>
          ) : item.installed ? (
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-1.5 min-w-0">
                <span className="px-2 py-0.5 rounded-full text-[10.5px] font-semibold studio-badge-emerald flex items-center gap-1 shrink-0">
                  <CheckCircle2 className="w-3 h-3" />
                  <span>已安装</span>
                </span>
                <span
                  title={item.installed_rel_path}
                  className="text-[10px] font-mono text-studio-muted truncate"
                >
                  {item.installed_rel_path}
                </span>
              </div>
              <button
                type="button"
                data-testid={`lora-apply-${item.id}`}
                disabled={applyingId === item.id}
                onClick={() => void handleApply(item)}
                className="h-7 px-2.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-[11px] font-semibold flex items-center gap-1 shrink-0 disabled:opacity-50"
              >
                {applyingId === item.id ? (
                  <Loader2 className="w-3 h-3 animate-spin" />
                ) : (
                  <Plus className="w-3 h-3" />
                )}
                <span>{targetButtonLabel}</span>
              </button>
            </div>
          ) : (
            <div className="space-y-1.5">
              {isTaskError && task?.error && (
                <div className="text-[10.5px] studio-rose-text leading-snug line-clamp-2" title={task.error}>
                  上次下载失败：{task.error}
                </div>
              )}
              <div className="flex items-center justify-between gap-2">
                <span
                  title={item.expected_rel_path}
                  className="text-[10px] font-mono text-studio-muted truncate"
                >
                  → {item.expected_rel_path}
                </span>
                <button
                  type="button"
                  data-testid={`lora-download-${item.id}`}
                  disabled={startingId === item.id}
                  onClick={() => void handleStartDownload(item)}
                  className="h-7 px-3 rounded-lg studio-soft-indigo-btn text-[11px] font-semibold flex items-center gap-1 shrink-0 disabled:opacity-50"
                >
                  {startingId === item.id ? (
                    <Loader2 className="w-3 h-3 animate-spin" />
                  ) : (
                    <Download className="w-3 h-3" />
                  )}
                  <span>{isTaskError ? '重新下载' : '一键下载'}</span>
                </button>
              </div>
            </div>
          )}
        </div>
      </div>
    );
  };

  return (
    <div
      data-testid="lora-hub-modal"
      className="fixed inset-0 z-50 bg-black/70 backdrop-blur-sm flex items-center justify-center p-3 sm:p-5"
      onClick={onClose}
    >
      <div
        className="w-full max-w-5xl h-[88vh] max-h-[820px] rounded-2xl bg-studio-panel border border-studio-borderStrong shadow-2xl flex flex-col overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Top Modal Header (strict single-row — close X ALWAYS pinned top-right! P1 #5) */}
        <div className="px-4 py-3 border-b border-studio-border flex items-center justify-between gap-3 shrink-0">
          <div className="flex items-center gap-2.5 min-w-0 flex-1">
            <div className="w-8 h-8 rounded-xl studio-badge-indigo flex items-center justify-center shrink-0">
              <Sparkles className="w-4 h-4" />
            </div>
            <div className="min-w-0 flex-1">
              <div className="flex items-center gap-1.5 min-w-0">
                <h2 className="text-sm font-semibold text-studio-text whitespace-nowrap shrink-0">
                  LoRA 智能推荐与下载中心
                </h2>
                <span className="px-1.5 py-0.5 rounded text-[10px] font-mono font-semibold studio-badge-indigo shrink-0">
                  {archDisplayLabel(architecture)}
                </span>
                {(styleName || stylePreset) && (
                  <span className="hidden lg:inline-block px-1.5 py-0.5 rounded text-[10px] font-medium studio-badge-cyan truncate max-w-[160px]">
                    {styleName || stylePreset}
                  </span>
                )}
                {activeTargetLabel && (
                  <span className="hidden xl:inline-block px-1.5 py-0.5 rounded text-[10px] font-medium studio-badge-neutral truncate max-w-[160px]">
                    目标: {activeTargetLabel}
                  </span>
                )}
              </div>
              <div className="flex items-center gap-2 text-[11px] text-studio-muted mt-0.5 min-w-0">
                <span className="flex items-center gap-1 font-mono truncate min-w-0" title={config?.loras_dir || ''}>
                  <FolderOpen className="w-3 h-3 shrink-0" />
                  <span className="truncate">{config?.loras_dir || '自动探测 ComfyUI models/loras…'}</span>
                </span>
                {config?.civitai_api_key_set && (
                  <span
                    data-testid="lora-civitai-key-pill"
                    className="px-1.5 py-0.5 rounded-full text-[10px] font-medium studio-badge-emerald flex items-center gap-1 shrink-0"
                  >
                    <KeyRound className="w-2.5 h-2.5" />
                    <span>Key 已配</span>
                  </span>
                )}
              </div>
            </div>
          </div>

          <div className="flex items-center gap-1.5 shrink-0">
            <button
              type="button"
              data-testid="lora-hub-settings-toggle"
              onClick={() => setSettingsOpen((v) => !v)}
              className={`h-8 px-2.5 rounded-lg border text-xs font-medium flex items-center gap-1.5 whitespace-nowrap transition ${
                settingsOpen
                  ? 'studio-badge-indigo'
                  : 'bg-studio-surface hover:bg-studio-hover border-studio-border text-studio-secondary hover:text-studio-text'
              }`}
            >
              <Settings2 className="w-3.5 h-3.5 shrink-0" />
              <span>API Key 与下载设置</span>
              {settingsOpen ? <ChevronUp className="w-3.5 h-3.5 shrink-0" /> : <ChevronDown className="w-3.5 h-3.5 shrink-0" />}
            </button>
            <button
              type="button"
              onClick={() => void loadRecommendations()}
              title="重新扫描本地已安装 LoRA"
              className="w-8 h-8 rounded-lg bg-studio-surface hover:bg-studio-hover border border-studio-border flex items-center justify-center text-studio-secondary hover:text-studio-text shrink-0"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${loadingCurated ? 'animate-spin' : ''}`} />
            </button>
            <button
              type="button"
              data-testid="lora-hub-close-btn"
              onClick={onClose}
              title="关闭 (ESC)"
              className="w-8 h-8 rounded-lg hover:bg-studio-surface flex items-center justify-center text-studio-secondary hover:text-studio-text shrink-0"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>

        {/* Collapsible Platform API Key & Download Directory Settings Bar */}
        {settingsOpen && (
          <div
            data-testid="lora-hub-settings-panel"
            className="px-4 py-3 border-b border-studio-border bg-studio-surface/70 space-y-3 shrink-0"
          >
            {/* ComfyUI LoRAs Directory */}
            <div className="flex items-center gap-2 flex-wrap">
              <label className="text-[11px] font-medium text-studio-secondary w-36 shrink-0">
                ComfyUI LoRA 目录
              </label>
              <input
                type="text"
                data-testid="lora-dir-input"
                value={dirInput}
                onChange={(e) => setDirInput(e.target.value)}
                placeholder="例如：X:\ComfyUI\models\loras"
                className="studio-input flex-1 min-w-[220px] h-8 px-2.5 text-xs font-mono"
              />
              <button
                type="button"
                disabled={savingConfig || !dirInput.trim()}
                onClick={() =>
                  void handleSaveConfig({ loras_dir: dirInput.trim() }, 'ComfyUI LoRA 下载目录已保存')
                }
                className="h-8 px-3 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-medium flex items-center gap-1 disabled:opacity-50"
              >
                <Check className="w-3.5 h-3.5" />
                <span>保存目录</span>
              </button>
            </div>

            {/* Civitai API Key & HF Token */}
            <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
              {/* Civitai API Key */}
              <div className="rounded-xl bg-studio-panel border border-studio-border p-2.5 space-y-2">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[11px] font-semibold text-studio-text flex items-center gap-1.5">
                    <KeyRound className="w-3.5 h-3.5 studio-amber-text" />
                    <span>Civitai API Key</span>
                  </span>
                  {config?.civitai_api_key_set ? (
                    <span className="px-1.5 py-0.5 rounded text-[10px] font-mono studio-badge-emerald">
                      已配置 {config.civitai_api_key_masked}
                    </span>
                  ) : (
                    <span className="px-1.5 py-0.5 rounded text-[10px] studio-badge-neutral">未配置</span>
                  )}
                </div>
                <div className="flex items-center gap-1.5">
                  <input
                    type="password"
                    data-testid="lora-civitai-key-input"
                    value={civitaiKeyInput}
                    onChange={(e) => setCivitaiKeyInput(e.target.value)}
                    placeholder="粘贴 Civitai API Key（仅存本机 ~/.mangaflow）"
                    className="studio-input flex-1 min-w-0 h-7 px-2 text-xs font-mono"
                  />
                  <button
                    type="button"
                    disabled={savingConfig || !civitaiKeyInput.trim()}
                    onClick={() =>
                      void handleSaveConfig(
                        { civitai_api_key: civitaiKeyInput.trim() },
                        'Civitai API Key 已加密级掩码保存至本机',
                      )
                    }
                    className="h-7 px-2.5 rounded-md bg-indigo-600 hover:bg-indigo-500 text-white text-[11px] font-medium disabled:opacity-40 shrink-0"
                  >
                    保存
                  </button>
                  {config?.civitai_api_key_set && (
                    <button
                      type="button"
                      disabled={savingConfig}
                      onClick={() =>
                        void handleSaveConfig({ clear_civitai_api_key: true }, '已清除本机 Civitai API Key')
                      }
                      className="h-7 px-2 rounded-md studio-danger-btn text-[11px] flex items-center shrink-0"
                      title="清除已保存的 Civitai API Key"
                    >
                      <Trash2 className="w-3 h-3" />
                    </button>
                  )}
                </div>
              </div>

              {/* HuggingFace Token */}
              <div className="rounded-xl bg-studio-panel border border-studio-border p-2.5 space-y-2">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[11px] font-semibold text-studio-text flex items-center gap-1.5">
                    <KeyRound className="w-3.5 h-3.5 studio-accent-text" />
                    <span>HuggingFace Token（可选）</span>
                  </span>
                  {config?.hf_token_set ? (
                    <span className="px-1.5 py-0.5 rounded text-[10px] font-mono studio-badge-emerald">
                      已配置 {config.hf_token_masked}
                    </span>
                  ) : (
                    <span className="px-1.5 py-0.5 rounded text-[10px] studio-badge-neutral">公开仓库免填</span>
                  )}
                </div>
                <div className="flex items-center gap-1.5">
                  <input
                    type="password"
                    data-testid="lora-hf-token-input"
                    value={hfTokenInput}
                    onChange={(e) => setHfTokenInput(e.target.value)}
                    placeholder="hf_...（访问受限仓库时填写）"
                    className="studio-input flex-1 min-w-0 h-7 px-2 text-xs font-mono"
                  />
                  <button
                    type="button"
                    disabled={savingConfig || !hfTokenInput.trim()}
                    onClick={() =>
                      void handleSaveConfig(
                        { hf_token: hfTokenInput.trim() },
                        'HuggingFace Token 已保存至本机',
                      )
                    }
                    className="h-7 px-2.5 rounded-md bg-indigo-600 hover:bg-indigo-500 text-white text-[11px] font-medium disabled:opacity-40 shrink-0"
                  >
                    保存
                  </button>
                  {config?.hf_token_set && (
                    <button
                      type="button"
                      disabled={savingConfig}
                      onClick={() =>
                        void handleSaveConfig({ clear_hf_token: true }, '已清除本机 HuggingFace Token')
                      }
                      className="h-7 px-2 rounded-md studio-danger-btn text-[11px] flex items-center shrink-0"
                      title="清除已保存的 HF Token"
                    >
                      <Trash2 className="w-3 h-3" />
                    </button>
                  )}
                </div>
              </div>
            </div>

            {/* Relaxed TLS Optional Escape Hatch */}
            <div className="flex items-center justify-between gap-3 flex-wrap text-[11px]">
              <label className="flex items-center gap-2 cursor-pointer text-studio-secondary">
                <input
                  type="checkbox"
                  checked={Boolean(config?.allow_relaxed_ssl)}
                  disabled={savingConfig}
                  onChange={(e) =>
                    void handleSaveConfig(
                      { allow_relaxed_ssl: e.target.checked },
                      e.target.checked ? '已启用宽松 TLS 校验（仅限异常时钟环境）' : '已恢复严格 TLS 证书校验',
                    )
                  }
                  className="accent-indigo-500 rounded"
                />
                <ShieldAlert className="w-3.5 h-3.5 studio-amber-text shrink-0" />
                <span>
                  允许宽松 TLS 校验（默认已内置 certifi 严格校验证书；仅当本机系统时钟严重超前导致证书过期报错时开启）
                </span>
              </label>
              <span className="text-[10.5px] text-studio-muted">
                安全提示：密钥仅保存在当前电脑用户目录，绝不写入漫画工程文件。
              </span>
            </div>
          </div>
        )}

        {/* Active Downloads Strip */}
        {downloads.some((d) => d.status === 'queued' || d.status === 'downloading') && (
          <div className="px-4 py-2 border-b border-studio-border bg-indigo-500/8 space-y-1.5 shrink-0">
            {downloads
              .filter((d) => d.status === 'queued' || d.status === 'downloading')
              .slice(0, 3)
              .map((t) => (
                <div key={t.id} className="flex items-center gap-3 text-[11px]">
                  <Loader2 className="w-3.5 h-3.5 animate-spin studio-accent-text shrink-0" />
                  <span className="font-mono font-medium text-studio-text truncate max-w-[260px]">
                    {t.filename}
                  </span>
                  <div className="flex-1 h-1.5 rounded-full bg-studio-surface overflow-hidden min-w-[100px]">
                    <div
                      className="h-full bg-indigo-500 transition-all duration-300"
                      style={{ width: `${Math.max(4, Math.min(100, t.progress_pct || 5))}%` }}
                    />
                  </div>
                  <span className="font-mono text-studio-secondary shrink-0">
                    {t.progress_pct.toFixed(1)}% · {formatBytesMb(t.downloaded_bytes)}
                    {t.total_bytes > 0 ? `/${formatBytesMb(t.total_bytes)}` : ''}
                    {t.speed_mbps > 0 ? ` · ${t.speed_mbps.toFixed(1)} MB/s` : ''}
                  </span>
                </div>
              ))}
          </div>
        )}

        {/* 3-Tab Navigation Bar */}
        <div className="px-4 pt-2.5 pb-2 border-b border-studio-border flex items-center justify-between gap-2 flex-wrap shrink-0">
          <div className="flex items-center gap-1 bg-studio-surface p-1 rounded-xl border border-studio-border">
            {(
              [
                { id: 'recommend', label: `智能推荐 (${curatedItems.length})`, icon: <Sparkles className="w-3.5 h-3.5" /> },
                { id: 'search', label: '在线搜索 (Civitai / HF)', icon: <Globe className="w-3.5 h-3.5" /> },
                { id: 'direct', label: '直链下载 (URL)', icon: <Link2 className="w-3.5 h-3.5" /> },
              ] as { id: HubTab; label: string; icon: React.ReactNode }[]
            ).map((t) => (
              <button
                key={t.id}
                type="button"
                data-testid={`lora-tab-${t.id}`}
                onClick={() => setActiveTab(t.id)}
                className={`h-8 px-3 rounded-lg text-xs font-medium flex items-center gap-1.5 transition ${
                  activeTab === t.id
                    ? 'bg-indigo-600 text-white shadow-sm'
                    : 'text-studio-secondary hover:text-studio-text'
                }`}
              >
                {t.icon}
                <span>{t.label}</span>
              </button>
            ))}
          </div>

          <div className="text-[11px] text-studio-muted">
            本地已检测到 <span className="font-mono font-semibold text-studio-text">{config?.installed_count ?? 0}</span> 个 .safetensors LoRA
          </div>
        </div>

        {/* Tab Body */}
        <div className="flex-1 min-h-0 overflow-y-auto studio-scroll p-4 space-y-4">
          {/* ================= TAB 1: SMART RECOMMENDATIONS ================= */}
          {activeTab === 'recommend' && (
            <>
              <div className="flex items-center justify-between gap-2 flex-wrap">
                {/* Architecture Pills */}
                <div className="flex items-center gap-1.5 flex-wrap">
                  <span className="text-[11px] text-studio-muted">架构:</span>
                  {(
                    [
                      { id: 'moss_image', label: 'MOSS-Image' },
                      { id: 'anima', label: 'Anima' },
                      { id: 'all', label: '全部' },
                    ] as { id: ArchFilter; label: string }[]
                  ).map((a) => (
                    <button
                      key={a.id}
                      type="button"
                      onClick={() => setArchFilter(a.id)}
                      className={`h-7 px-2.5 rounded-lg text-[11px] font-medium border transition ${
                        archFilter === a.id
                          ? 'bg-indigo-600 border-indigo-500 text-white'
                          : 'bg-studio-surface border-studio-border text-studio-secondary hover:text-studio-text'
                      }`}
                    >
                      {a.label}
                    </button>
                  ))}

                  <span className="text-[11px] text-studio-muted ml-2">分类:</span>
                  {(
                    [
                      { id: 'all', label: '全部' },
                      { id: 'style', label: '画风 Style' },
                      { id: 'character_ref', label: '人物一致性' },
                      { id: 'edit_control', label: '精修控图' },
                      { id: 'speed', label: '加速' },
                    ] as { id: CatFilter; label: string }[]
                  ).map((c) => (
                    <button
                      key={c.id}
                      type="button"
                      onClick={() => setCatFilter(c.id)}
                      className={`h-7 px-2.5 rounded-lg text-[11px] font-medium border transition ${
                        catFilter === c.id
                          ? 'studio-badge-indigo'
                          : 'bg-studio-surface border-studio-border text-studio-secondary hover:text-studio-text'
                      }`}
                    >
                      {c.label}
                    </button>
                  ))}
                </div>

                {/* Inline Quick Filter */}
                <div className="relative w-52">
                  <Search className="w-3.5 h-3.5 text-studio-muted absolute left-2.5 top-1/2 -translate-y-1/2 pointer-events-none" />
                  <input
                    type="text"
                    value={curatedFilterQuery}
                    onChange={(e) => setCuratedFilterQuery(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter') void loadRecommendations();
                    }}
                    placeholder="筛选精选 LoRA…"
                    className="studio-input w-full h-7 pl-7 pr-2 text-xs"
                  />
                </div>
              </div>

              {loadingCurated ? (
                <div className="py-16 flex items-center justify-center gap-2 text-xs text-studio-muted">
                  <Loader2 className="w-4 h-4 animate-spin studio-accent-text" />
                  <span>正在扫描本地 ComfyUI LoRA 并计算推荐匹配度…</span>
                </div>
              ) : curatedItems.length === 0 ? (
                <div className="py-16 text-center text-xs text-studio-muted space-y-2">
                  <div>当前筛选条件下暂无精选推荐项。</div>
                  <button
                    type="button"
                    onClick={() => {
                      setArchFilter('all');
                      setCatFilter('all');
                      setCuratedFilterQuery('');
                    }}
                    className="h-7 px-3 rounded-lg studio-soft-indigo-btn text-xs"
                  >
                    重置筛选条件
                  </button>
                </div>
              ) : (
                <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                  {curatedItems.map((item) => renderItemCard(item))}
                </div>
              )}
            </>
          )}

          {/* ================= TAB 2: LIVE ONLINE SEARCH (CIVITAI & HUGGINGFACE) ================= */}
          {activeTab === 'search' && (
            <div className="space-y-3.5">
              {/* Source Switcher + Search Controls */}
              <div className="rounded-xl bg-studio-surface/75 border border-studio-border p-3 space-y-2.5">
                <div className="flex items-center gap-2 flex-wrap">
                  <div className="flex items-center gap-1 bg-studio-panel p-1 rounded-lg border border-studio-border">
                    <button
                      type="button"
                      data-testid="lora-search-source-civitai"
                      onClick={() => setSearchSource('civitai')}
                      className={`h-7 px-3 rounded-md text-xs font-medium transition ${
                        searchSource === 'civitai'
                          ? 'bg-indigo-600 text-white shadow-sm'
                          : 'text-studio-secondary hover:text-studio-text'
                      }`}
                    >
                      Civitai 站点
                    </button>
                    <button
                      type="button"
                      data-testid="lora-search-source-hf"
                      onClick={() => setSearchSource('huggingface')}
                      className={`h-7 px-3 rounded-md text-xs font-medium transition ${
                        searchSource === 'huggingface'
                          ? 'bg-indigo-600 text-white shadow-sm'
                          : 'text-studio-secondary hover:text-studio-text'
                      }`}
                    >
                      HuggingFace
                    </button>
                  </div>

                  <select
                    value={searchArch}
                    onChange={(e) => setSearchArch(e.target.value)}
                    className="studio-select h-8 px-2 text-xs"
                  >
                    <option value="moss_image">架构: MOSS-Image</option>
                    <option value="anima">架构: Anima</option>
                    <option value="sdxl">架构: SDXL / Illustrious</option>
                    <option value="flux">架构: Flux</option>
                    <option value="all">架构: 全部</option>
                  </select>

                  <div className="flex-1 min-w-[200px] flex items-center gap-1.5">
                    <input
                      type="text"
                      data-testid="lora-search-input"
                      value={searchQuery}
                      onChange={(e) => setSearchQuery(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter' && !searching) void handleRunSearch();
                      }}
                      placeholder={
                        searchSource === 'civitai'
                          ? '搜索 Civitai LoRA（如 watercolor、90s anime、Ghibli，留空按热门浏览）…'
                          : '搜索 HuggingFace LoRA（如 moss-image anime、anima style）…'
                      }
                      className="studio-input flex-1 h-8 px-2.5 text-xs"
                    />
                    <button
                      type="button"
                      data-testid="lora-search-submit-btn"
                      disabled={searching}
                      onClick={() => void handleRunSearch()}
                      className="h-8 px-3.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-semibold flex items-center gap-1.5 shrink-0 disabled:opacity-50"
                    >
                      {searching ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Search className="w-3.5 h-3.5" />}
                      <span>检索</span>
                    </button>
                  </div>
                </div>

                {/* Quick Suggestion Chips */}
                <div className="flex items-center gap-1.5 flex-wrap">
                  <span className="text-[10.5px] text-studio-muted">快捷搜索：</span>
                  {QUICK_SEARCH_CHIPS.map((chip) => (
                    <button
                      key={chip}
                      type="button"
                      onClick={() => {
                        const targetSrc = chip.startsWith('moss-image') || chip === 'anima style' ? 'huggingface' : searchSource;
                        setSearchSource(targetSrc);
                        setSearchQuery(chip);
                        void handleRunSearch(chip, targetSrc);
                      }}
                      className="px-2 py-0.5 rounded-md bg-studio-panel hover:bg-studio-hover border border-studio-border text-[10.5px] text-studio-secondary hover:text-studio-text transition"
                    >
                      {chip}
                    </button>
                  ))}
                </div>

                {searchSource === 'civitai' && !config?.civitai_api_key_set && (
                  <div className="p-2 rounded-lg studio-badge-amber text-[11px] flex items-center justify-between gap-2">
                    <span className="flex items-center gap-1.5">
                      <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
                      <span>尚未配置 Civitai API Key：公开检索可用，但下载需要鉴权的模型前请先在设置栏填入 API Key。</span>
                    </span>
                    <button
                      type="button"
                      onClick={() => setSettingsOpen(true)}
                      className="px-2 py-0.5 rounded bg-studio-panel border border-studio-border text-studio-text text-[10.5px] shrink-0"
                    >
                      去配置
                    </button>
                  </div>
                )}
              </div>

              {searchError && (
                <div className="p-3 rounded-xl studio-error-banner text-xs flex items-start gap-2">
                  <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
                  <span>{searchError}</span>
                </div>
              )}

              {searching ? (
                <div className="py-14 flex items-center justify-center gap-2 text-xs text-studio-muted">
                  <Loader2 className="w-4 h-4 animate-spin studio-accent-text" />
                  <span>正在实时查询 {searchSource === 'civitai' ? 'Civitai' : 'HuggingFace'} 在线 LoRA 仓库…</span>
                </div>
              ) : searchItems.length > 0 ? (
                <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                  {searchItems.map((item) => renderItemCard(item))}
                </div>
              ) : (
                <div className="py-14 text-center text-xs text-studio-muted space-y-2">
                  <div>
                    {hasSearchedOnce
                      ? '未找到匹配的 .safetensors LoRA 文件，可尝试更换关键词或切换 Civitai / HuggingFace 源。'
                      : '点击上方快捷搜索词或输入关键词，即可实时检索并一键下载到 ComfyUI models/loras/ 目录。'}
                  </div>
                </div>
              )}
            </div>
          )}

          {/* ================= TAB 3: DIRECT URL / CIVITAI PAGE DOWNLOAD ================= */}
          {activeTab === 'direct' && (
            <div className="max-w-2xl mx-auto space-y-4">
              <div className="rounded-xl bg-studio-surface/75 border border-studio-border p-4 space-y-3.5">
                <div className="space-y-1">
                  <h3 className="text-xs font-semibold text-studio-text">直链或 Civitai 模型页一键下载</h3>
                  <p className="text-[11px] text-studio-muted leading-relaxed">
                    支持粘贴任意 <span className="font-mono">.safetensors</span> 直链（HuggingFace、Civitai Download API、镜像站），
                    或直接粘贴 Civitai 模型网页地址（如 <span className="font-mono">https://civitai.com/models/1738546</span>），系统将自动解析对应架构版本并校验文件头后原子写入 ComfyUI 目录。
                  </p>
                </div>

                <div className="space-y-1">
                  <label className="text-[11px] font-medium text-studio-secondary block">
                    下载链接或 Civitai 模型页 URL *
                  </label>
                  <input
                    type="text"
                    data-testid="lora-direct-url-input"
                    value={directUrl}
                    onChange={(e) => setDirectUrl(e.target.value)}
                    placeholder="https://civitai.com/models/1738546 或 https://huggingface.co/.../resolve/main/xxx.safetensors"
                    className="studio-input w-full h-9 px-3 text-xs font-mono"
                  />
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  <div className="space-y-1">
                    <label className="text-[11px] font-medium text-studio-secondary block">
                      保存文件名（可选，留空自动推断）
                    </label>
                    <input
                      type="text"
                      data-testid="lora-direct-filename-input"
                      value={directFilename}
                      onChange={(e) => setDirectFilename(e.target.value)}
                      placeholder="例如：my_anime_style.safetensors"
                      className="studio-input w-full h-8 px-2.5 text-xs font-mono"
                    />
                  </div>
                  <div className="space-y-1">
                    <label className="text-[11px] font-medium text-studio-secondary block">
                      子目录分类（相对 models/loras/）
                    </label>
                    <input
                      type="text"
                      data-testid="lora-direct-subdir-input"
                      value={directSubdir}
                      onChange={(e) => setDirectSubdir(e.target.value)}
                      placeholder="例如：MOSS/Style"
                      className="studio-input w-full h-8 px-2.5 text-xs font-mono"
                    />
                  </div>
                </div>

                {/* Quick Subdir Preset Chips */}
                <div className="flex items-center gap-1.5 flex-wrap">
                  <span className="text-[10.5px] text-studio-muted">常用子目录：</span>
                  {SUBDIR_PRESETS.map((sub) => (
                    <button
                      key={sub}
                      type="button"
                      onClick={() => setDirectSubdir(sub)}
                      className={`px-2 py-0.5 rounded text-[10.5px] font-mono border transition ${
                        directSubdir === sub
                          ? 'studio-badge-indigo'
                          : 'bg-studio-panel border-studio-border text-studio-secondary hover:text-studio-text'
                      }`}
                    >
                      {sub}
                    </button>
                  ))}
                </div>

                <div className="space-y-1">
                  <label className="text-[11px] font-medium text-studio-secondary block">
                    临时鉴权 Token（可选；留空自动复用设置中已保存的 Civitai Key / HF Token）
                  </label>
                  <input
                    type="password"
                    value={directToken}
                    onChange={(e) => setDirectToken(e.target.value)}
                    placeholder="仅本次下载生效，不写入磁盘"
                    className="studio-input w-full h-8 px-2.5 text-xs font-mono"
                  />
                </div>

                <div className="pt-2 flex items-center justify-between gap-2 flex-wrap">
                  <span className="text-[11px] font-mono text-studio-muted truncate max-w-[360px]">
                    目标目录：{config?.loras_dir || '自动探测'}
                  </span>
                  <button
                    type="button"
                    data-testid="lora-direct-download-btn"
                    disabled={startingDirect || !directUrl.trim()}
                    onClick={() => void handleDirectDownload()}
                    className="h-9 px-4 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-semibold flex items-center gap-1.5 disabled:opacity-50"
                  >
                    {startingDirect ? (
                      <Loader2 className="w-3.5 h-3.5 animate-spin" />
                    ) : (
                      <Download className="w-3.5 h-3.5" />
                    )}
                    <span>立即下载到 ComfyUI</span>
                  </button>
                </div>
              </div>

              {/* Recent Downloads History inside Direct Tab */}
              {downloads.length > 0 && (
                <div className="rounded-xl bg-studio-surface/60 border border-studio-border p-3 space-y-2">
                  <div className="text-[11px] font-semibold text-studio-secondary">最近下载任务 ({downloads.length})</div>
                  <div className="space-y-1.5">
                    {downloads.slice(0, 6).map((t) => (
                      <div
                        key={t.id}
                        className="rounded-lg bg-studio-panel border border-studio-border px-2.5 py-2 flex items-center justify-between gap-2 text-[11px]"
                      >
                        <div className="min-w-0 flex-1">
                          <div className="font-mono text-studio-text truncate">{t.filename}</div>
                          <div className="text-[10px] text-studio-muted truncate">
                            {t.status === 'error' ? t.error : t.comfy_rel_path}
                          </div>
                        </div>
                        <div className="shrink-0 flex items-center gap-2">
                          {t.status === 'done' ? (
                            <>
                              <span className="px-1.5 py-0.5 rounded text-[10px] studio-badge-emerald">完成</span>
                              <button
                                type="button"
                                onClick={() => void onApplyLora(t.comfy_rel_path, 0.65, [])}
                                className="h-6 px-2 rounded bg-indigo-600 hover:bg-indigo-500 text-white text-[10.5px] font-medium"
                              >
                                装配
                              </button>
                            </>
                          ) : t.status === 'error' ? (
                            <span className="px-1.5 py-0.5 rounded text-[10px] studio-badge-rose">失败</span>
                          ) : (
                            <span className="font-mono text-[10.5px] studio-accent-text">
                              {t.progress_pct.toFixed(0)}%
                            </span>
                          )}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}
        </div>
      </div>

      {/* Full-Size LoRA Visual Style Preview Lightbox */}
      {livePreviewItem && (() => {
        const lbTask = findTaskForItem(livePreviewItem);
        const lbDownloading = lbTask && (lbTask.status === 'queued' || lbTask.status === 'downloading');
        const lbImgSrc = livePreviewItem.preview_proxy_url || livePreviewItem.preview_url || '';
        return (
          <div
            data-testid="lora-preview-lightbox"
            className="fixed inset-0 z-[60] bg-black/82 backdrop-blur-sm flex items-center justify-center p-4 sm:p-6"
            onClick={(e) => {
              e.stopPropagation();
              setPreviewItem(null);
            }}
          >
            <div
              className="w-full max-w-4xl max-h-[90vh] rounded-2xl bg-studio-panel border border-studio-borderStrong shadow-2xl flex flex-col overflow-hidden"
              onClick={(e) => e.stopPropagation()}
            >
              {/* Lightbox Header */}
              <div className="px-4 py-3 border-b border-studio-border flex items-center justify-between gap-3 shrink-0">
                <div className="min-w-0">
                  <div className="flex items-center gap-2 flex-wrap">
                    <span
                      className={`px-1.5 py-0.5 rounded text-[10px] font-medium ${
                        livePreviewItem.source === 'civitai' ? 'studio-badge-amber' : 'studio-badge-indigo'
                      }`}
                    >
                      {livePreviewItem.source === 'civitai' ? 'Civitai' : 'HuggingFace'}
                    </span>
                    <h3 className="text-sm font-semibold text-studio-text truncate">
                      {livePreviewItem.title_zh || livePreviewItem.name}
                    </h3>
                    <span className="px-1.5 py-0.5 rounded bg-studio-surface border border-studio-border font-mono text-[10.5px] text-studio-secondary">
                      {livePreviewItem.base_model}
                    </span>
                  </div>
                  <div className="text-[11px] text-studio-muted mt-0.5 truncate">
                    {livePreviewItem.name} · 推荐权重 {livePreviewItem.recommended_weight.toFixed(2)}
                    {livePreviewItem.size_mb > 0 ? ` · ${livePreviewItem.size_mb} MB` : ''}
                  </div>
                </div>
                <button
                  type="button"
                  data-testid="lora-preview-lightbox-close"
                  onClick={() => setPreviewItem(null)}
                  className="w-8 h-8 rounded-lg hover:bg-studio-surface flex items-center justify-center text-studio-secondary hover:text-studio-text shrink-0"
                  title="关闭预览 (ESC)"
                >
                  <X className="w-4 h-4" />
                </button>
              </div>

              {/* High-Res Sample Image Stage */}
              <div className="flex-1 min-h-0 overflow-auto bg-black/40 flex items-center justify-center p-4">
                {lbImgSrc ? (
                  <img
                    src={lbImgSrc}
                    alt={livePreviewItem.title_zh || livePreviewItem.name}
                    className="max-w-full max-h-[62vh] rounded-xl object-contain shadow-lg"
                  />
                ) : (
                  <div className="py-20 text-xs text-studio-muted">暂无预览图片</div>
                )}
              </div>

              {/* Lightbox Metadata + Direct Download / Apply Footer */}
              <div className="px-4 py-3 border-t border-studio-border bg-studio-surface/65 space-y-2.5 shrink-0">
                <p className="text-xs text-studio-secondary leading-relaxed">{livePreviewItem.reason_zh}</p>
                <div className="flex items-center justify-between gap-3 flex-wrap">
                  <div className="flex items-center gap-1.5 flex-wrap text-[11px]">
                    {livePreviewItem.trigger_words && livePreviewItem.trigger_words.length > 0 && (
                      <span className="px-2 py-0.5 rounded studio-badge-cyan font-mono">
                        触发词: {livePreviewItem.trigger_words.join(', ')}
                      </span>
                    )}
                    {livePreviewItem.repo_url && (
                      <a
                        href={livePreviewItem.repo_url}
                        target="_blank"
                        rel="noreferrer"
                        className="px-2 py-0.5 rounded bg-studio-panel border border-studio-border text-studio-secondary hover:text-studio-text inline-flex items-center gap-1"
                      >
                        <span>打开原模型页</span>
                        <ExternalLink className="w-3 h-3" />
                      </a>
                    )}
                  </div>

                  <div className="flex items-center gap-2 shrink-0">
                    {lbDownloading && lbTask ? (
                      <span className="px-3 py-1.5 rounded-lg studio-badge-indigo text-xs font-mono flex items-center gap-1.5">
                        <Loader2 className="w-3.5 h-3.5 animate-spin" />
                        <span>
                          下载中 {lbTask.progress_pct.toFixed(1)}% · {formatBytesMb(lbTask.downloaded_bytes)}
                        </span>
                      </span>
                    ) : livePreviewItem.installed ? (
                      <button
                        type="button"
                        disabled={applyingId === livePreviewItem.id}
                        onClick={() => void handleApply(livePreviewItem)}
                        className="h-8 px-3.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-semibold flex items-center gap-1.5 disabled:opacity-50"
                      >
                        {applyingId === livePreviewItem.id ? (
                          <Loader2 className="w-3.5 h-3.5 animate-spin" />
                        ) : (
                          <Plus className="w-3.5 h-3.5" />
                        )}
                        <span>{targetButtonLabel}</span>
                      </button>
                    ) : (
                      <button
                        type="button"
                        disabled={startingId === livePreviewItem.id}
                        onClick={() => void handleStartDownload(livePreviewItem)}
                        className="h-8 px-3.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-semibold flex items-center gap-1.5 disabled:opacity-50"
                      >
                        {startingId === livePreviewItem.id ? (
                          <Loader2 className="w-3.5 h-3.5 animate-spin" />
                        ) : (
                          <Download className="w-3.5 h-3.5" />
                        )}
                        <span>一键下载到 ComfyUI</span>
                      </button>
                    )}
                  </div>
                </div>
              </div>
            </div>
          </div>
        );
      })()}
    </div>
  );
};
