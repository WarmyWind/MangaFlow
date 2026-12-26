import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  ChevronDown,
  ChevronRight,
  Contrast,
  Crop,
  Dices,
  Download,
  Eraser,
  Hand,
  Image as ImageIcon,
  Layers,
  Loader2,
  Maximize2,
  PaintBucket,
  Paintbrush,
  Plus,
  Redo2,
  RefreshCw,
  RotateCcw,
  Sliders,
  Sparkles,
  Square,
  Trash2,
  Undo2,
  Upload,
  X,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import { studioApi } from '../api/client';
import {
  ANIMA_DEFAULTS,
  MOSS_IMAGE_DEFAULTS,
  formatProviderLabel,
  normalizeProviderId,
  shortComfyPresetLabel,
} from '../utils/formatters';
import type {
  ArchitectureOption,
  BackendCapabilities,
  ComfyArchitecture,
  InpaintRunResult,
  InpaintTarget,
  InpaintTargetKind,
  LoraBinding,
  PanelGenerationParams,
  ProjectDetail,
  ProviderId,
} from '../types/studio';

interface InpaintModalProps {
  open: boolean;
  studioMode?: 'easy' | 'pro';
  target: InpaintTarget | null;
  projectDetail: ProjectDetail | null;
  backends: BackendCapabilities | null;
  onClose: () => void;
  onInpaintComplete: (res: InpaintRunResult) => void;
  onRollbackPanel?: (projectId: string, panelId: string, version: number) => Promise<void>;
  onRefreshBackends?: () => Promise<void> | void;
}

const DEFAULT_ARCHITECTURES: ArchitectureOption[] = [
  { id: 'anima', label: 'Anima (UNET + Qwen CLIP)' },
  { id: 'moss_image', label: 'MOSS-Image (DiT + Qwen3.5)' },
  { id: 'sdxl', label: 'SDXL / Illustrious / Pony' },
  { id: 'flux', label: 'Flux (UNET)' },
  { id: 'custom', label: '自定义 (Custom)' },
];

const MASK_COLORS = [
  { id: 'magenta', label: '霓虹洋红', rgb: [244, 63, 94] as [number, number, number], hex: '#f43f5e' },
  { id: 'cyan', label: '亮青', rgb: [6, 182, 212] as [number, number, number], hex: '#06b6d4' },
  { id: 'emerald', label: '翠绿', rgb: [16, 185, 129] as [number, number, number], hex: '#10b981' },
];

interface AssetOption {
  key: string;
  kind: InpaintTargetKind;
  targetId: string;
  label: string;
  group: string;
  imageUrl: string;
  params?: PanelGenerationParams | null;
}

function parseLoraLabel(raw: string): { folder: string; stem: string } {
  const norm = raw.replace(/\\/g, '/');
  const parts = norm.split('/').filter(Boolean);
  const file = parts[parts.length - 1] || raw;
  const stem = file.replace(/\.(safetensors|ckpt|pt|bin)$/i, '');
  const folder = parts.length >= 2 ? parts[parts.length - 2] : '';
  return { folder, stem };
}

export const InpaintModal: React.FC<InpaintModalProps> = ({
  open,
  studioMode = 'pro',
  target,
  projectDetail,
  backends,
  onClose,
  onInpaintComplete,
  onRollbackPanel,
  onRefreshBackends,
}) => {
  // Target state initialized synchronously from `target` (ZERO Render-1 standalone flash! BB-QA-R2-01)
  const [activeKind, setActiveKind] = useState<InpaintTargetKind>(() => target?.kind ?? 'standalone');
  const [activeTargetId, setActiveTargetId] = useState<string>(() => target?.targetId ?? 'standalone');
  const [activeLabel, setActiveLabel] = useState<string>(() => target?.label ?? '任意本地图像');
  const [activeImageSrc, setActiveImageSrc] = useState<string>(() => target?.imageUrl ?? '');
  const [imageLoading, setImageLoading] = useState<boolean>(() => Boolean(target?.imageUrl));
  const [localUploadDataUrl, setLocalUploadDataUrl] = useState<string>('');
  const [standaloneHistory, setStandaloneHistory] = useState<string[]>([]);
  const [dragOver, setDragOver] = useState(false);

  // Canvas painter refs & state
  const leftPaneRef = useRef<HTMLDivElement>(null);
  const paintViewportRef = useRef<HTMLDivElement>(null);
  const baseCanvasRef = useRef<HTMLCanvasElement>(null);
  const maskCanvasRef = useRef<HTMLCanvasElement>(null);
  const uploadInputRef = useRef<HTMLInputElement>(null);
  const drawingRef = useRef(false);
  const panningRef = useRef(false);
  const panStartRef = useRef<{ x: number; y: number; scrollLeft: number; scrollTop: number }>({
    x: 0,
    y: 0,
    scrollLeft: 0,
    scrollTop: 0,
  });
  const lastPtRef = useRef<{ x: number; y: number } | null>(null);
  const rectStartRef = useRef<{ x: number; y: number } | null>(null);
  const undoStackRef = useRef<ImageData[]>([]);
  const redoStackRef = useRef<ImageData[]>([]);

  const [stageSize, setStageSize] = useState<{ w: number; h: number }>({ w: 820, h: 680 });
  const [tool, setTool] = useState<'brush' | 'rect' | 'eraser' | 'pan'>('brush');
  const [spaceHeld, setSpaceHeld] = useState(false);
  const [isPanning, setIsPanning] = useState(false);
  const [maskHidden, setMaskHidden] = useState(false);
  const [brushSize, setBrushSize] = useState<number>(42);
  const [maskColorId, setMaskColorId] = useState<string>('magenta');
  const [maskOpacity, setMaskOpacity] = useState<number>(0.56);
  const [stageZoom, setStageZoom] = useState<number>(1.0);
  const [maskCoverage, setMaskCoverage] = useState<number>(0);
  const [imgDims, setImgDims] = useState<{ w: number; h: number }>({ w: 1024, h: 1024 });
  const [cursorState, setCursorState] = useState<{ visible: boolean; x: number; y: number; scale: number }>({
    visible: false,
    x: 0,
    y: 0,
    scale: 1,
  });
  const [rectPreview, setRectPreview] = useState<{ x: number; y: number; w: number; h: number } | null>(null);

  // Before / After Comparison state
  const [compareResult, setCompareResult] = useState<InpaintRunResult | null>(null);
  const [rollbackVersion, setRollbackVersion] = useState<number | null>(null);
  const panelVersions = useRef(new Map<string, number>());
  const [splitPct, setSplitPct] = useState<number>(50);
  const draggingSplitRef = useRef(false);
  const compareStageRef = useRef<HTMLDivElement>(null);

  // Right Inspector Tabs & Full Custom Redraw Parameters
  const [rightTab, setRightTab] = useState<'mask' | 'params'>('mask');
  const [localInstruction, setLocalInstruction] = useState('');
  const [basePrompt, setBasePrompt] = useState('');
  const [negative, setNegative] = useState('');
  const [showBasePrompt, setShowBasePrompt] = useState(false);
  const [showClipVae, setShowClipVae] = useState(false);

  const [denoise, setDenoise] = useState<number>(0.72);
  const [featherRadius, setFeatherRadius] = useState<number>(8);
  const [maskExpand, setMaskExpand] = useState<number>(8);
  const [cropOnly, setCropOnly] = useState<boolean>(false);
  const [cropPadding, setCropPadding] = useState<number>(64);

  const [provider, setProvider] = useState<ProviderId>('comfyui');
  const [architecture, setArchitecture] = useState<ComfyArchitecture>('anima');
  const [model, setModel] = useState<string>('');
  const [clipName, setClipName] = useState<string>('');
  const [vaeName, setVaeName] = useState<string>('');
  const [loras, setLoras] = useState<LoraBinding[]>([]);
  const [loraToAdd, setLoraToAdd] = useState<string>('');
  const [steps, setSteps] = useState<number>(28);
  const [cfg, setCfg] = useState<number>(4.5);
  const [samplerName, setSamplerName] = useState<string>('er_sde');
  const [scheduler, setScheduler] = useState<string>('simple');
  const [seed, setSeed] = useState<number>(-1);
  const [seedInput, setSeedInput] = useState<string>('-1');
  const [keepOriginalSize, setKeepOriginalSize] = useState<boolean>(true);
  const keepOriginalSizeRef = useRef<boolean>(true);
  keepOriginalSizeRef.current = keepOriginalSize;
  const [width, setWidth] = useState<number>(1024);
  const [height, setHeight] = useState<number>(1024);
  const [apiType, setApiType] = useState<'nano_banana' | 'openai_compat'>('nano_banana');
  const [apiProtocol, setApiProtocol] = useState<string>('interactions');
  const [baseUrl, setBaseUrl] = useState<string>('');
  const [apiKey, setApiKey] = useState<string>('');

  const [submitting, setSubmitting] = useState(false);
  const [rollingBack, setRollingBack] = useState(false);
  const [errorMsg, setErrorMsg] = useState('');

  const activeMaskColor = MASK_COLORS.find((c) => c.id === maskColorId) || MASK_COLORS[0];

  // Build project asset switcher options (panels + character refs + location refs + pages)
  const assetOptions = useMemo<AssetOption[]>(() => {
    const list: AssetOption[] = [];
    if (projectDetail) {
      for (const pg of projectDetail.pages || []) {
        for (const pnl of pg.panels || []) {
          if (pnl.image_url) {
            list.push({
              key: `panel:${pnl.panel_id}`,
              kind: 'panel',
              targetId: pnl.panel_id,
              label: `P${pg.page} 分格 ${pnl.panel_id}`,
              group: '漫画分格',
              imageUrl: pnl.image_url,
              params: pnl,
            });
          }
        }
        if (pg.composed_url) {
          list.push({
            key: `page:${pg.page}`,
            kind: 'page',
            targetId: String(pg.page),
            label: `成品页 第 ${pg.page} 页`,
            group: '合页成品',
            imageUrl: pg.composed_url,
          });
        }
      }
      for (const ch of projectDetail.characters || []) {
        if (ch.ref_url) {
          list.push({
            key: `character_ref:${ch.id}`,
            kind: 'character_ref',
            targetId: ch.id,
            label: `角色设定 · ${ch.name}`,
            group: '设定参考图',
            imageUrl: ch.ref_url,
          });
        }
      }
      for (const loc of projectDetail.locations || []) {
        if (loc.ref_url) {
          list.push({
            key: `location_ref:${loc.id}`,
            kind: 'location_ref',
            targetId: loc.id,
            label: `场景设定 · ${loc.name}`,
            group: '设定参考图',
            imageUrl: loc.ref_url,
          });
        }
      }
    }
    // Always synthesize the active non-standalone target into dropdown options if projectDetail hasn't refreshed yet (BB-QA-R1-03)!
    if (activeKind !== 'standalone' && activeTargetId && activeImageSrc) {
      const k = `${activeKind}:${activeTargetId}`;
      if (!list.some((item) => item.key === k)) {
        const grp =
          activeKind === 'character_ref' || activeKind === 'location_ref'
            ? '设定参考图'
            : activeKind === 'page'
              ? '合页成品'
              : '漫画分格';
        list.unshift({
          key: k,
          kind: activeKind,
          targetId: activeTargetId,
          label: activeLabel || activeTargetId,
          group: grp,
          imageUrl: activeImageSrc,
          params: target?.initialParams,
        });
      }
    }
    return list;
  }, [projectDetail, activeKind, activeTargetId, activeImageSrc, activeLabel, target]);

  const applyInitialParams = useCallback(
    (p: PanelGenerationParams | null | undefined) => {
      const comfyModels = backends?.comfyui.models || [];
      const fallbackLocal = comfyModels[0] || ANIMA_DEFAULTS.model;
      const prov: ProviderId = normalizeProviderId(p?.provider, {
        api_key: p?.api_key,
        base_url: p?.base_url,
        model: p?.model,
      });
      const arch = ((p?.architecture as ComfyArchitecture) || 'anima') as ComfyArchitecture;
      const validArch: ComfyArchitecture = ['anima', 'moss_image', 'sdxl', 'flux', 'custom'].includes(arch)
        ? arch
        : 'anima';
      setProvider(prov);
      setArchitecture(validArch);
      if (prov === 'comfyui') {
        const defaultForArch = validArch === 'moss_image' ? MOSS_IMAGE_DEFAULTS.model : fallbackLocal;
        const m = p?.model || defaultForArch;
        setModel(m.startsWith('agy-') || m.startsWith('gemini-') || m.startsWith('gpt-') ? defaultForArch : m);
      } else {
        const m = p?.model || 'gemini-3.1-flash-image';
        setModel(m.startsWith('agy-') || /\.(safetensors|ckpt|gguf)$/i.test(m) ? 'gemini-3.1-flash-image' : m);
      }
      setClipName(p?.clip_name || (validArch === 'moss_image' ? MOSS_IMAGE_DEFAULTS.clip_name : ''));
      setVaeName(p?.vae_name || (validArch === 'moss_image' ? MOSS_IMAGE_DEFAULTS.vae_name : ''));
      setLoras(Array.isArray(p?.loras) ? p.loras.map((x) => ({ ...x })) : []);
      setSteps(p?.steps || (validArch === 'moss_image' ? MOSS_IMAGE_DEFAULTS.steps : 28));
      setCfg(p?.cfg ?? (validArch === 'moss_image' ? MOSS_IMAGE_DEFAULTS.cfg : 4.5));
      setSamplerName(p?.sampler_name || (validArch === 'moss_image' ? MOSS_IMAGE_DEFAULTS.sampler_name : 'er_sde'));
      setScheduler(p?.scheduler || 'simple');
      setSeed(-1);
      setSeedInput('-1');
      setWidth(p?.width || 1024);
      setHeight(p?.height || 1024);
      setBasePrompt(p?.prompt_danbooru || p?.prompt_natural || '');
      setNegative(p?.negative_prompt || 'low quality, worst quality, blurry, watermark, text, speech bubble');
      setDenoise(p?.denoise ?? 0.72);
      setApiType(p?.api_type || 'nano_banana');
      setApiProtocol(p?.protocol || 'interactions');
      setBaseUrl(p?.base_url || '');
      setApiKey(p?.api_key || '');
    },
    [backends],
  );

  // Keep applyInitialParams in a ref so backends updates NEVER re-reset the active target! (BB-QA-R2-01)
  const applyInitialParamsRef = useRef(applyInitialParams);
  applyInitialParamsRef.current = applyInitialParams;

  // Sync state when modal opens or explicit target changes — ALWAYS reset sticky tool/zoom/error! (BB-UX-R1-04)
  useEffect(() => {
    if (!open) return;
    setCompareResult(null);
    setSplitPct(50);
    setErrorMsg('');
    setLocalInstruction('');
    setShowBasePrompt(false);
    setShowClipVae(false);
    setRightTab('mask');
    setTool(target?.initialTool === 'eraser' ? 'eraser' : 'brush');
    setSpaceHeld(false);
    setIsPanning(false);
    setMaskHidden(false);
    setStageZoom(1.0);
    setMaskCoverage(0);
    setKeepOriginalSize(true);
    setCropOnly(false);
    setCropPadding(64);
    setMaskExpand(8);
    setFeatherRadius(8);
    setLocalUploadDataUrl('');
    setStandaloneHistory([]);
    undoStackRef.current = [];
    redoStackRef.current = [];

    if (target) {
      setActiveKind(target.kind);
      setActiveTargetId(target.targetId);
      setActiveLabel(target.label);
      setActiveImageSrc(target.imageUrl);
      setImageLoading(Boolean(target.imageUrl));
      applyInitialParamsRef.current(target.initialParams);
    } else {
      setActiveKind('standalone');
      setActiveTargetId('standalone');
      setActiveLabel('任意本地图像');
      setActiveImageSrc('');
      setImageLoading(false);
      applyInitialParamsRef.current(null);
    }
  }, [open, target]);

  // If a non-standalone target was opened while projectDetail was still refreshing, auto-hydrate imageUrl from assetOptions!
  useEffect(() => {
    if (!open || activeKind === 'standalone' || activeImageSrc) return;
    const match = assetOptions.find((a) => a.kind === activeKind && a.targetId === activeTargetId);
    if (match?.imageUrl) {
      setActiveImageSrc(match.imageUrl);
      setImageLoading(true);
    }
  }, [open, activeKind, activeTargetId, activeImageSrc, assetOptions]);

  const getMaskCtx = useCallback((): CanvasRenderingContext2D | null => {
    const mc = maskCanvasRef.current;
    if (!mc) return null;
    return mc.getContext('2d', { willReadFrequently: true });
  }, []);

  const recomputeCoverage = useCallback(() => {
    const mc = maskCanvasRef.current;
    const ctx = getMaskCtx();
    if (!mc || !ctx || mc.width === 0 || mc.height === 0) {
      setMaskCoverage(0);
      return;
    }
    const data = ctx.getImageData(0, 0, mc.width, mc.height).data;
    let painted = 0;
    const total = mc.width * mc.height;
    // Fast strided sampling for huge canvases while staying exact on normal ones
    const stride = total > 800000 ? 4 : 1;
    let sampled = 0;
    for (let px = 0; px < total; px += stride) {
      sampled += 1;
      if (data[px * 4 + 3] > 24) painted += 1;
    }
    setMaskCoverage(sampled > 0 ? Math.round((painted / sampled) * 1000) / 10 : 0);
  }, [getMaskCtx]);

  // Measure left stage container via ResizeObserver so wide (21:9) & tall (9:16) panels ALWAYS fit 100% inside stage (QA-V2-R2-01)
  useEffect(() => {
    if (!open) return;
    const el = leftPaneRef.current;
    if (!el) return;
    const update = () => {
      const rect = el.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        setStageSize({ w: rect.width, h: rect.height });
      }
    };
    update();
    const ro = new ResizeObserver(update);
    ro.observe(el);
    return () => ro.disconnect();
  }, [open]);

  // Load base image onto canvas ONLY when image source or modal/compare state changes — NEVER on keepOriginalSize toggle (QA-V2-R1-02)!
  useEffect(() => {
    if (!open || !activeImageSrc || compareResult) {
      setImageLoading(false);
      return;
    }
    let cancelled = false;
    setImageLoading(true);
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => {
      if (cancelled) return;
      const bc = baseCanvasRef.current;
      const mc = maskCanvasRef.current;
      if (!bc || !mc) {
        setImageLoading(false);
        return;
      }
      bc.width = img.naturalWidth || 1024;
      bc.height = img.naturalHeight || 1024;
      mc.width = bc.width;
      mc.height = bc.height;
      setImgDims({ w: bc.width, h: bc.height });
      if (keepOriginalSizeRef.current) {
        setWidth(Math.max(256, Math.round(bc.width / 16) * 16));
        setHeight(Math.max(256, Math.round(bc.height / 16) * 16));
      }
      const bctx = bc.getContext('2d', { willReadFrequently: true });
      const mctx = mc.getContext('2d', { willReadFrequently: true });
      if (bctx && mctx) {
        bctx.clearRect(0, 0, bc.width, bc.height);
        bctx.drawImage(img, 0, 0, bc.width, bc.height);
        mctx.clearRect(0, 0, mc.width, mc.height);
        undoStackRef.current = [];
        redoStackRef.current = [];
        setMaskCoverage(0);
      }
      setImageLoading(false);
    };
    img.onerror = () => {
      if (!cancelled) setImageLoading(false);
    };
    img.src = activeImageSrc;
    return () => {
      cancelled = true;
    };
  }, [open, activeImageSrc, compareResult]);

  // Local arbitrary image upload / drag-drop loader (resets sticky eraser, zoom, instruction & error! BB-UX-R1-04)
  const handleLoadLocalFile = (file: File | null) => {
    if (!file || !file.type.startsWith('image/')) {
      if (file) setErrorMsg('请选择 PNG / JPG / WebP 图像文件');
      return;
    }
    const reader = new FileReader();
    reader.onload = () => {
      const url = String(reader.result || '');
      setLocalUploadDataUrl(url);
      setStandaloneHistory([]);
      setActiveKind('standalone');
      setActiveTargetId(file.name.replace(/\.[^.]+$/, '') || 'standalone');
      setActiveLabel(`本地图像 · ${file.name}`);
      setActiveImageSrc(url);
      setCompareResult(null);
      setTool('brush');
      setStageZoom(1.0);
      setMaskHidden(false);
      setLocalInstruction('');
      setErrorMsg('');
    };
    reader.readAsDataURL(file);
  };

  const handleSelectAssetOption = (key: string) => {
    if (key === 'standalone:upload') {
      uploadInputRef.current?.click();
      return;
    }
    const found = assetOptions.find((a) => a.key === key);
    if (!found) return;
    setLocalUploadDataUrl('');
    setStandaloneHistory([]);
    setActiveKind(found.kind);
    setActiveTargetId(found.targetId);
    setActiveLabel(found.label);
    setActiveImageSrc(found.imageUrl);
    setCompareResult(null);
    setTool('brush');
    setStageZoom(1.0);
    setMaskHidden(false);
    setErrorMsg('');
    if (found.params) applyInitialParams(found.params);
  };

  const handleSwitchProvider = (nextProv: ProviderId) => {
    setProvider(nextProv);
    const comfyModels = backends?.comfyui.models || [];
    const fallbackLocal =
      architecture === 'moss_image'
        ? MOSS_IMAGE_DEFAULTS.model
        : comfyModels[0] || ANIMA_DEFAULTS.model;
    if (nextProv === 'comfyui') {
      if (!model || model.startsWith('agy-') || model.startsWith('gemini-') || model.startsWith('gpt-')) {
        setModel(fallbackLocal);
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
    } else if (nextArch === 'anima') {
      if (model.toLowerCase().includes('moss')) setModel(ANIMA_DEFAULTS.model);
      setClipName(ANIMA_DEFAULTS.clip_name);
      setVaeName(ANIMA_DEFAULTS.vae_name);
      setSteps(ANIMA_DEFAULTS.steps);
      setCfg(ANIMA_DEFAULTS.cfg);
      setSamplerName(ANIMA_DEFAULTS.sampler_name);
      setScheduler(ANIMA_DEFAULTS.scheduler);
    }
  };

  const applyComfyPreset = (presetId: string) => {
    const preset = backends?.comfyui.presets.find((p) => p.id === presetId);
    if (!preset) return;
    setProvider('comfyui');
    setArchitecture(preset.architecture || (preset.id.includes('moss') ? 'moss_image' : 'anima'));
    setModel(preset.unet_name);
    setClipName(preset.clip_name);
    setVaeName(preset.vae_name);
    setSteps(preset.steps);
    setCfg(preset.cfg);
    setSamplerName(preset.sampler_name);
    setScheduler(preset.scheduler);
  };

  const handleAddLora = () => {
    const candidate = loraToAdd || backends?.comfyui.loras[0]?.name || '';
    if (!candidate) return;
    if (loras.some((l) => l.name === candidate)) return;
    setLoras((prev) => [...prev, { name: candidate, strength: 0.75, enabled: true }]);
  };

  const pushStrokeSnapshot = () => {
    const mc = maskCanvasRef.current;
    const ctx = getMaskCtx();
    if (!mc || !ctx) return;
    undoStackRef.current.push(ctx.getImageData(0, 0, mc.width, mc.height));
    if (undoStackRef.current.length > 30) undoStackRef.current.shift();
    redoStackRef.current = [];
  };

  const getCanvasPoint = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const mc = maskCanvasRef.current!;
    const rect = mc.getBoundingClientRect();
    const scaleX = mc.width / Math.max(1, rect.width);
    const scaleY = mc.height / Math.max(1, rect.height);
    return {
      x: (e.clientX - rect.left) * scaleX,
      y: (e.clientY - rect.top) * scaleY,
      displayX: e.clientX - rect.left,
      displayY: e.clientY - rect.top,
      displayScale: rect.width / Math.max(1, mc.width),
      rectW: rect.width,
      rectH: rect.height,
    };
  };

  const drawStroke = (from: { x: number; y: number }, to: { x: number; y: number }) => {
    const ctx = getMaskCtx();
    if (!ctx) return;
    ctx.save();
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.lineWidth = brushSize;
    if (tool === 'eraser') {
      ctx.globalCompositeOperation = 'destination-out';
      ctx.strokeStyle = 'rgba(0,0,0,1)';
    } else {
      ctx.globalCompositeOperation = 'source-over';
      const [r, g, b] = activeMaskColor.rgb;
      ctx.strokeStyle = `rgba(${r}, ${g}, ${b}, 0.92)`;
    }
    ctx.beginPath();
    ctx.moveTo(from.x, from.y);
    ctx.lineTo(to.x, to.y);
    ctx.stroke();
    ctx.restore();
  };

  const onPointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    // Spacebar hold, Hand (H) tool, or middle-mouse drag -> PAN stage cleanly, NEVER paint! (BB-UX-R1-01)
    if (tool === 'pan' || spaceHeld || e.button === 1) {
      e.preventDefault();
      e.currentTarget.setPointerCapture(e.pointerId);
      const vp = paintViewportRef.current;
      panningRef.current = true;
      setIsPanning(true);
      panStartRef.current = {
        x: e.clientX,
        y: e.clientY,
        scrollLeft: vp ? vp.scrollLeft : 0,
        scrollTop: vp ? vp.scrollTop : 0,
      };
      return;
    }
    if (e.button !== 0) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    if (errorMsg) setErrorMsg('');
    if (maskHidden) setMaskHidden(false);
    const pt = getCanvasPoint(e);
    setCursorState({ visible: true, x: pt.displayX, y: pt.displayY, scale: pt.displayScale });
    pushStrokeSnapshot();
    drawingRef.current = true;
    if (tool === 'rect') {
      rectStartRef.current = { x: pt.x, y: pt.y };
      setRectPreview({ x: pt.displayX, y: pt.displayY, w: 0, h: 0 });
    } else {
      lastPtRef.current = pt;
      drawStroke(pt, { x: pt.x + 0.1, y: pt.y + 0.1 });
    }
  };

  const onPointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (panningRef.current) {
      const vp = paintViewportRef.current;
      if (vp) {
        vp.scrollLeft = panStartRef.current.scrollLeft - (e.clientX - panStartRef.current.x);
        vp.scrollTop = panStartRef.current.scrollTop - (e.clientY - panStartRef.current.y);
      }
      return;
    }
    const pt = getCanvasPoint(e);
    setCursorState({
      visible: tool !== 'pan' && !spaceHeld,
      x: pt.displayX,
      y: pt.displayY,
      scale: pt.displayScale,
    });
    if (!drawingRef.current) return;
    if (tool === 'rect' && rectStartRef.current) {
      const startDispX = rectStartRef.current.x * pt.displayScale;
      const startDispY = rectStartRef.current.y * pt.displayScale;
      setRectPreview({
        x: Math.min(startDispX, pt.displayX),
        y: Math.min(startDispY, pt.displayY),
        w: Math.abs(pt.displayX - startDispX),
        h: Math.abs(pt.displayY - startDispY),
      });
    } else if (lastPtRef.current) {
      drawStroke(lastPtRef.current, pt);
      lastPtRef.current = pt;
    }
  };

  const onPointerUp = (e?: React.PointerEvent<HTMLCanvasElement>) => {
    if (panningRef.current) {
      panningRef.current = false;
      setIsPanning(false);
      return;
    }
    if (!drawingRef.current) return;
    drawingRef.current = false;
    if (tool === 'rect' && rectStartRef.current && e) {
      const pt = getCanvasPoint(e);
      const ctx = getMaskCtx();
      if (ctx) {
        const x0 = Math.min(rectStartRef.current.x, pt.x);
        const y0 = Math.min(rectStartRef.current.y, pt.y);
        const rw = Math.abs(pt.x - rectStartRef.current.x);
        const rh = Math.abs(pt.y - rectStartRef.current.y);
        if (rw > 2 && rh > 2) {
          const [r, g, b] = activeMaskColor.rgb;
          ctx.save();
          ctx.globalCompositeOperation = 'source-over';
          ctx.fillStyle = `rgba(${r}, ${g}, ${b}, 0.92)`;
          ctx.fillRect(x0, y0, rw, rh);
          ctx.restore();
        }
      }
      rectStartRef.current = null;
      setRectPreview(null);
    }
    lastPtRef.current = null;
    recomputeCoverage();
  };

  const handleStageWheel = (e: React.WheelEvent<HTMLDivElement>) => {
    if (!e.ctrlKey && !e.metaKey) return;
    e.preventDefault();
    const delta = e.deltaY < 0 ? 0.15 : -0.15;
    setStageZoom((z) => Math.max(0.5, Math.min(2.5, Math.round((z + delta) * 100) / 100)));
  };

  const handleUndoStroke = useCallback(() => {
    const mc = maskCanvasRef.current;
    const ctx = getMaskCtx();
    const snap = undoStackRef.current.pop();
    if (mc && ctx && snap) {
      redoStackRef.current.push(ctx.getImageData(0, 0, mc.width, mc.height));
      if (redoStackRef.current.length > 30) redoStackRef.current.shift();
      ctx.putImageData(snap, 0, 0);
      recomputeCoverage();
    }
  }, [getMaskCtx, recomputeCoverage]);

  const handleRedoStroke = useCallback(() => {
    const mc = maskCanvasRef.current;
    const ctx = getMaskCtx();
    const snap = redoStackRef.current.pop();
    if (mc && ctx && snap) {
      undoStackRef.current.push(ctx.getImageData(0, 0, mc.width, mc.height));
      ctx.putImageData(snap, 0, 0);
      recomputeCoverage();
    }
  }, [getMaskCtx, recomputeCoverage]);

  // Modal-scoped Photoshop / CSP creative hotkeys (ZERO leak to Canvas behind modal! BB-QA-R1-02 + BB-UX-R1-03)
  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      const targetEl = e.target as HTMLElement | null;
      const inField =
        Boolean(targetEl) &&
        (['INPUT', 'TEXTAREA', 'SELECT'].includes(targetEl!.tagName) || targetEl!.isContentEditable);

      if (e.key === 'Escape') {
        e.preventDefault();
        e.stopPropagation();
        if (!submitting && !rollingBack) onClose();
        return;
      }
      if (inField) return;

      if (e.code === 'Space') {
        e.preventDefault();
        setSpaceHeld(true);
        return;
      }
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
        e.preventDefault();
        e.stopPropagation();
        if (e.shiftKey) {
          handleRedoStroke();
        } else {
          handleUndoStroke();
        }
        return;
      }
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'y') {
        e.preventDefault();
        e.stopPropagation();
        handleRedoStroke();
        return;
      }
      const k = e.key.toLowerCase();
      if (k === 'b') {
        e.preventDefault();
        setTool('brush');
      } else if (k === 'r') {
        e.preventDefault();
        setTool('rect');
      } else if (k === 'e') {
        e.preventDefault();
        setTool('eraser');
      } else if (k === 'h') {
        e.preventDefault();
        setTool('pan');
      } else if (e.key === '[') {
        e.preventDefault();
        setBrushSize((s) => Math.max(4, s - (e.shiftKey ? 20 : 8)));
      } else if (e.key === ']') {
        e.preventDefault();
        setBrushSize((s) => Math.min(160, s + (e.shiftKey ? 20 : 8)));
      } else if (e.key === '\\' || k === 'q') {
        e.preventDefault();
        setMaskHidden((h) => !h);
      } else if (e.key === '0') {
        e.preventDefault();
        setStageZoom(1.0);
      }
    };
    const onKeyUp = (e: KeyboardEvent) => {
      if (e.code === 'Space') {
        setSpaceHeld(false);
        panningRef.current = false;
        setIsPanning(false);
      }
    };
    window.addEventListener('keydown', onKeyDown, true);
    window.addEventListener('keyup', onKeyUp, true);
    return () => {
      window.removeEventListener('keydown', onKeyDown, true);
      window.removeEventListener('keyup', onKeyUp, true);
    };
  }, [open, submitting, rollingBack, onClose, handleUndoStroke, handleRedoStroke]);

  const handleChangeMaskColor = (nextId: string) => {
    setMaskColorId(nextId);
    const mc = maskCanvasRef.current;
    const ctx = getMaskCtx();
    const nextColor = MASK_COLORS.find((c) => c.id === nextId);
    if (!mc || !ctx || !nextColor) return;
    const imgData = ctx.getImageData(0, 0, mc.width, mc.height);
    const [r, g, b] = nextColor.rgb;
    for (let i = 0; i < imgData.data.length; i += 4) {
      if (imgData.data[i + 3] > 24) {
        imgData.data[i] = r;
        imgData.data[i + 1] = g;
        imgData.data[i + 2] = b;
      }
    }
    ctx.putImageData(imgData, 0, 0);
  };

  const handleFillAll = () => {
    const mc = maskCanvasRef.current;
    const ctx = getMaskCtx();
    if (!mc || !ctx) return;
    pushStrokeSnapshot();
    const [r, g, b] = activeMaskColor.rgb;
    ctx.fillStyle = `rgba(${r}, ${g}, ${b}, 0.92)`;
    ctx.fillRect(0, 0, mc.width, mc.height);
    recomputeCoverage();
  };

  const handleInvertMask = () => {
    const mc = maskCanvasRef.current;
    const ctx = getMaskCtx();
    if (!mc || !ctx) return;
    pushStrokeSnapshot();
    const imgData = ctx.getImageData(0, 0, mc.width, mc.height);
    const [r, g, b] = activeMaskColor.rgb;
    for (let i = 0; i < imgData.data.length; i += 4) {
      const wasPainted = imgData.data[i + 3] > 24;
      if (wasPainted) {
        imgData.data[i + 3] = 0;
      } else {
        imgData.data[i] = r;
        imgData.data[i + 1] = g;
        imgData.data[i + 2] = b;
        imgData.data[i + 3] = 235;
      }
    }
    ctx.putImageData(imgData, 0, 0);
    recomputeCoverage();
  };

  const handleClearMask = () => {
    const mc = maskCanvasRef.current;
    const ctx = getMaskCtx();
    if (!mc || !ctx) return;
    pushStrokeSnapshot();
    ctx.clearRect(0, 0, mc.width, mc.height);
    recomputeCoverage();
  };

  const exportBinaryMaskDataUrl = (): { dataUrl: string; hasPixels: boolean } => {
    const mc = maskCanvasRef.current;
    const mctx = getMaskCtx();
    if (!mc || !mctx) return { dataUrl: '', hasPixels: false };

    const srcData = mctx.getImageData(0, 0, mc.width, mc.height);
    const outCanvas = document.createElement('canvas');
    outCanvas.width = mc.width;
    outCanvas.height = mc.height;
    const octx = outCanvas.getContext('2d', { willReadFrequently: true })!;
    const outImg = octx.createImageData(mc.width, mc.height);
    let hasPixels = false;

    for (let i = 0; i < srcData.data.length; i += 4) {
      const alpha = srcData.data[i + 3];
      const v = alpha > 24 ? 255 : 0;
      if (v === 255) hasPixels = true;
      outImg.data[i] = v;
      outImg.data[i + 1] = v;
      outImg.data[i + 2] = v;
      outImg.data[i + 3] = 255;
    }
    octx.putImageData(outImg, 0, 0);
    return { dataUrl: outCanvas.toDataURL('image/png'), hasPixels };
  };

  const handleRunInpaint = async () => {
    setErrorMsg('');
    if (!activeImageSrc) {
      setErrorMsg('请先选择一个画格/设定图，或点击「上传任意本地图片」拖入图像。');
      return;
    }
    if (provider === 'comfyui' && backends && !backends.comfyui.online) {
      setErrorMsg('ComfyUI 本地服务当前未连接，请先启动 ComfyUI 并点击「重新检测」，或切换到「外部生图 API」。');
      return;
    }
    const { dataUrl, hasPixels } = exportBinaryMaskDataUrl();
    if (!hasPixels) {
      setErrorMsg('请先在左侧画面上涂抹或框选需要局部重绘的区域（或点击「全选」/「反转」）。');
      return;
    }

    const cleanInstruction = localInstruction.trim();
    const cleanBase = basePrompt.trim() || cleanInstruction;

    // Capture source data URL for standalone uploads or when user continued editing from previous result
    let sourceDataUrl = localUploadDataUrl;
    if (!sourceDataUrl && activeKind === 'standalone' && baseCanvasRef.current) {
      sourceDataUrl = baseCanvasRef.current.toDataURL('image/png');
    }

    const payload: Record<string, unknown> = {
      project_id: activeKind === 'standalone' ? '_scratch' : projectDetail?.id || target?.projectId || '_scratch',
      panel_id: activeKind === 'panel' ? activeTargetId : activeTargetId || 'standalone',
      target_kind: activeKind,
      target_id: activeTargetId || 'standalone',
      mode: 'inpaint',
      provider,
      architecture: provider === 'comfyui' ? architecture : provider,
      model,
      clip_name: clipName || undefined,
      vae_name: vaeName || undefined,
      loras,
      steps,
      cfg,
      sampler_name: samplerName,
      scheduler,
      seed,
      width,
      height,
      keep_original_size: keepOriginalSize,
      denoise,
      feather_radius: featherRadius,
      mask_expand: maskExpand,
      inpaint_crop_only: cropOnly,
      crop_padding: cropPadding,
      edit_instruction: cleanInstruction,
      prompt_natural: cleanBase,
      prompt_danbooru: cleanBase,
      negative_prompt: negative,
      mask_image_data_url: dataUrl,
      api_type: apiType,
      protocol: apiProtocol,
      base_url: baseUrl || undefined,
      api_key: apiKey || undefined,
    };
    if (sourceDataUrl) {
      payload.source_image_data_url = sourceDataUrl;
    }

    setSubmitting(true);
    try {
      const res = await studioApi.runInpaint(payload);
      if (activeKind === 'panel') {
        const versions = res.generation_params?.versions ?? [];
        // An earlier version can be active after a rollback, even if newer renders exist.
        const initialVersion = target?.kind === 'panel' && target.targetId === activeTargetId
          ? target.initialParams?.active_version : null;
        const previous = panelVersions.current.get(activeTargetId) ?? initialVersion ??
          assetOptions.find((asset) => asset.kind === 'panel' && asset.targetId === activeTargetId)?.params?.active_version ??
          versions.at(-2)?.version;
        const current = res.generation_params?.active_version ?? versions.at(-1)?.version;
        setRollbackVersion(previous != null && previous !== current && versions.some((v) => v.version === previous)
          ? previous : null);
        if (current != null) panelVersions.current.set(activeTargetId, current);
      }
      onInpaintComplete(res);
      if (activeKind === 'standalone' && activeImageSrc) {
        setStandaloneHistory((prev) => [...prev.slice(-9), activeImageSrc]);
      }
      setCompareResult(res);
      setSplitPct(50);
    } catch (e) {
      setErrorMsg(e instanceof Error ? e.message : String(e));
    } finally {
      setSubmitting(false);
    }
  };

  const handleDownloadResult = () => {
    if (!compareResult?.image_data_url) return;
    const a = document.createElement('a');
    a.href = compareResult.image_data_url;
    a.download = `inpaint_${activeTargetId || 'image'}_${compareResult.seed || Date.now()}.png`;
    a.click();
  };

  const handleRollbackFromCompare = async () => {
    if (activeKind === 'standalone') {
      const prevSrc = standaloneHistory[standaloneHistory.length - 1];
      if (!prevSrc) return;
      setStandaloneHistory((prev) => prev.slice(0, -1));
      setActiveImageSrc(prevSrc);
      setLocalUploadDataUrl(prevSrc);
      setCompareResult(null);
      setTool('brush');
      setStageZoom(1.0);
      return;
    }
    if (!onRollbackPanel || activeKind !== 'panel' || !projectDetail?.id) return;
    if (rollbackVersion === null) return;
    setRollingBack(true);
    try {
      await onRollbackPanel(projectDetail.id, activeTargetId, rollbackVersion);
      panelVersions.current.set(activeTargetId, rollbackVersion);
      if (compareResult?.before_data_url) setActiveImageSrc(compareResult.before_data_url);
      setErrorMsg('');
      setCompareResult(null);
      setTool('brush');
      setStageZoom(1.0);
    } catch (error) {
      setErrorMsg(error instanceof Error ? error.message : String(error));
    } finally {
      setRollingBack(false);
    }
  };

  const updateSplitFromPointer = (clientX: number) => {
    const el = compareStageRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const pct = ((clientX - rect.left) / Math.max(1, rect.width)) * 100;
    setSplitPct(Math.max(2, Math.min(98, pct)));
  };

  if (!open) return null;

  const architectures = backends?.comfyui.architectures?.length
    ? backends.comfyui.architectures
    : DEFAULT_ARCHITECTURES;
  const activeLorasCount = loras.filter((l) => l.enabled !== false).length;
  const selectKey =
    activeKind === 'standalone' ? 'standalone:current' : `${activeKind}:${activeTargetId}`;

  // Exact fitted display dimensions for painter & compare stages (never clips wide 1536x640 or tall panels!)
  const availPaintW = Math.max(200, stageSize.w - 40);
  const availPaintH = Math.max(180, stageSize.h - 84);
  const paintFitScale = Math.min(availPaintW / Math.max(1, imgDims.w), availPaintH / Math.max(1, imgDims.h), 1);
  const paintDispW = Math.max(64, Math.floor(imgDims.w * paintFitScale * stageZoom));
  const paintDispH = Math.max(64, Math.floor(imgDims.h * paintFitScale * stageZoom));

  const compW = compareResult?.width || imgDims.w;
  const compH = compareResult?.height || imgDims.h;
  const availCompH = Math.max(180, stageSize.h - 140);
  const compFitScale = Math.min(availPaintW / Math.max(1, compW), availCompH / Math.max(1, compH), 1);
  const compDispW = Math.max(64, Math.floor(compW * compFitScale));
  const compDispH = Math.max(64, Math.floor(compH * compFitScale));

  return (
    <div
      data-testid="inpaint-modal"
      className="fixed inset-0 z-50 bg-black/70 backdrop-blur-sm flex items-center justify-center p-2.5 lg:p-4"
    >
      <div className="w-full max-w-[1280px] h-[90vh] rounded-2xl bg-studio-panel border border-studio-borderStrong shadow-float flex flex-col overflow-hidden">
        {/* Header with Arbitrary-Image Target Switcher & Upload */}
        <div className="h-13 px-4 py-2 border-b border-studio-border flex items-center justify-between gap-2 shrink-0">
          <div className="flex items-center gap-2.5 min-w-0">
            <Paintbrush className="w-4 h-4 studio-rose-text shrink-0" />
            <h2 className="text-sm font-semibold text-studio-text whitespace-nowrap">
              涂抹局部重绘工作室
            </h2>
            <select
              data-testid="inpaint-target-select"
              value={selectKey}
              disabled={submitting || rollingBack}
              onChange={(e) => handleSelectAssetOption(e.target.value)}
              className="studio-select h-7 px-2 text-xs max-w-[260px]"
            >
              {activeKind === 'standalone' && (
                <option value="standalone:current">{activeLabel || '任意本地图像'}</option>
              )}
              {assetOptions.map((opt) => (
                <option key={opt.key} value={opt.key}>
                  [{opt.group}] {opt.label}
                </option>
              ))}
              <option value="standalone:upload">+ 上传任意本地图片…</option>
            </select>

            <input
              ref={uploadInputRef}
              type="file"
              accept="image/*"
              className="hidden"
              onChange={(e) => handleLoadLocalFile(e.target.files?.[0] || null)}
            />
            <button
              type="button"
              data-testid="inpaint-upload-btn"
              disabled={submitting || rollingBack}
              onClick={() => uploadInputRef.current?.click()}
              className="h-7 px-2.5 rounded-md studio-soft-indigo-btn text-xs font-medium flex items-center gap-1 whitespace-nowrap shrink-0"
            >
              <Upload className="w-3.5 h-3.5" />
              <span>上传任意本地图片</span>
            </button>
          </div>

          <button
            type="button"
            disabled={submitting || rollingBack}
            title={compareResult ? '关闭并保留当前结果' : '关闭'}
            onClick={onClose}
            className="w-8 h-8 rounded-lg hover:bg-studio-surface flex items-center justify-center text-studio-muted hover:text-studio-text shrink-0"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Main Split: Painter / Compare Stage + 2-Tab Custom Redraw Inspector */}
        <div className="flex-1 min-h-0 flex flex-col lg:flex-row overflow-hidden">
          {/* Left Stage */}
          <div
            ref={leftPaneRef}
            data-testid="inpaint-stage-pane"
            onDragOver={(e) => {
              e.preventDefault();
              setDragOver(true);
            }}
            onDragLeave={() => setDragOver(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragOver(false);
              const f = e.dataTransfer.files?.[0];
              if (f) handleLoadLocalFile(f);
            }}
            className="flex-1 min-w-0 flex flex-col bg-studio-app border-b lg:border-b-0 lg:border-r border-studio-border overflow-hidden relative"
          >
            {/* Top Stage Bar: Compare-Mode Info Bar when compareResult is active, else Single-Row Brush Toolbar (UX-V2-R1-05) */}
            {compareResult && compareResult.image_data_url ? (
              <div
                data-testid="inpaint-compare-toolbar"
                className="px-3.5 py-2 border-b border-studio-border bg-studio-panel/90 flex items-center justify-between gap-2 shrink-0 text-xs"
              >
                <div className="flex items-center gap-2 min-w-0">
                  <div role="group" aria-label="A/B 对比" className="flex items-center gap-1 shrink-0">
                    {([['A 原图', 100], ['A/B 对比', 50], ['B 重绘', 0]] as const).map(([label, value]) => {
                      const selected = value === 50 ? splitPct > 0 && splitPct < 100 : splitPct === value;
                      return (
                        <button type="button" key={label} aria-pressed={selected} onClick={() => setSplitPct(value)}
                          className={`h-8 px-2 rounded-lg text-[12px] font-semibold ${selected
                            ? 'studio-badge-indigo' : 'text-studio-secondary hover:bg-studio-hover'}`}>{label}</button>
                      );
                    })}
                  </div>
                  <span className="text-studio-secondary truncate">拖动中线检查边界与融合效果</span>
                </div>
                <span className="font-mono text-[11px] text-studio-muted shrink-0">
                  分割线 {Math.round(splitPct)}%
                </span>
              </div>
            ) : (
            <div
              data-testid="inpaint-brush-toolbar"
              className="px-2.5 py-1.5 border-b border-studio-border bg-studio-panel/90 flex items-center gap-1 shrink-0 flex-nowrap overflow-x-auto studio-scroll whitespace-nowrap"
            >
              <button
                type="button"
                data-testid="inpaint-tool-brush"
                title="画笔涂抹遮罩 (快捷键 B)"
                onClick={() => setTool('brush')}
                className={`h-7 px-2 py-1 rounded-md text-[11px] font-medium flex items-center gap-1 shrink-0 transition ${
                  tool === 'brush'
                    ? 'bg-rose-600 text-white shadow-sm'
                    : 'bg-studio-surface text-studio-secondary hover:text-studio-text'
                }`}
              >
                <Paintbrush className="w-3.5 h-3.5" />
                <span>画笔</span>
              </button>
              <button
                type="button"
                data-testid="inpaint-tool-rect"
                onClick={() => setTool('rect')}
                title="拖拽矩形框快速涂抹遮罩 (快捷键 R)"
                className={`h-7 px-2 py-1 rounded-md text-[11px] font-medium flex items-center gap-1 shrink-0 transition ${
                  tool === 'rect'
                    ? 'bg-indigo-600 text-white shadow-sm'
                    : 'bg-studio-surface text-studio-secondary hover:text-studio-text'
                }`}
              >
                <Square className="w-3.5 h-3.5" />
                <span>框选</span>
              </button>
              <button
                type="button"
                data-testid="inpaint-tool-eraser"
                title="橡皮擦除遮罩 (快捷键 E)"
                onClick={() => setTool('eraser')}
                className={`h-7 px-2 py-1 rounded-md text-[11px] font-medium flex items-center gap-1 shrink-0 transition ${
                  tool === 'eraser'
                    ? 'bg-sky-600 text-white shadow-sm'
                    : 'bg-studio-surface text-studio-secondary hover:text-studio-text'
                }`}
              >
                <Eraser className="w-3.5 h-3.5" />
                <span>橡皮</span>
              </button>
              <button
                type="button"
                data-testid="inpaint-tool-pan"
                title="抓手平移画布 (快捷键 H / 按住空格拖动 / 中键拖动)"
                onClick={() => setTool('pan')}
                className={`h-7 px-2 py-1 rounded-md text-[11px] font-medium flex items-center gap-1 shrink-0 transition ${
                  tool === 'pan' || spaceHeld
                    ? 'bg-amber-600 text-white shadow-sm'
                    : 'bg-studio-surface text-studio-secondary hover:text-studio-text'
                }`}
              >
                <Hand className="w-3.5 h-3.5" />
                <span>抓手</span>
              </button>

              {/* Brush Size */}
              <div className="flex items-center gap-1 px-1 shrink-0">
                <input
                  type="range"
                  min={4}
                  max={160}
                  value={brushSize}
                  onChange={(e) => setBrushSize(parseInt(e.target.value, 10))}
                  className="studio-range w-14"
                  title="笔刷大小 (快捷键 [ / ])"
                />
                <span data-testid="inpaint-brush-size" className="text-[10.5px] font-mono text-studio-text w-8">
                  {brushSize}px
                </span>
              </div>

              {/* 3 Mask Tint Dots */}
              <div className="flex items-center gap-1 px-1.5 border-l border-studio-border shrink-0">
                {MASK_COLORS.map((mc) => (
                  <button
                    key={mc.id}
                    type="button"
                    title={`遮罩色：${mc.label} (按 Q 或 \\ 临时隐藏遮罩)`}
                    onClick={() => handleChangeMaskColor(mc.id)}
                    className={`w-4 h-4 rounded-full border-2 transition shrink-0 ${
                      maskColorId === mc.id ? 'border-white scale-110 shadow' : 'border-transparent opacity-70 hover:opacity-100'
                    }`}
                    style={{ backgroundColor: mc.hex }}
                  />
                ))}
              </div>

              {/* Stage Zoom */}
              <div className="flex items-center gap-0.5 px-1.5 border-l border-studio-border shrink-0">
                <button
                  type="button"
                  title="缩小 (Ctrl+滚轮)"
                  onClick={() => setStageZoom((z) => Math.max(0.5, Math.round((z - 0.15) * 100) / 100))}
                  className="w-6 h-6 rounded hover:bg-studio-surface flex items-center justify-center text-studio-secondary hover:text-studio-text"
                >
                  <ZoomOut className="w-3.5 h-3.5" />
                </button>
                <button
                  type="button"
                  title="重置 100% (快捷键 0)"
                  onClick={() => setStageZoom(1.0)}
                  className="px-1 text-[10.5px] font-mono text-studio-secondary hover:text-studio-text"
                >
                  {Math.round(stageZoom * 100)}%
                </button>
                <button
                  type="button"
                  title="放大 (Ctrl+滚轮)"
                  onClick={() => setStageZoom((z) => Math.min(2.5, Math.round((z + 0.15) * 100) / 100))}
                  className="w-6 h-6 rounded hover:bg-studio-surface flex items-center justify-center text-studio-secondary hover:text-studio-text"
                >
                  <ZoomIn className="w-3.5 h-3.5" />
                </button>
                <button
                  type="button"
                  title="适应窗口 (快捷键 0)"
                  onClick={() => setStageZoom(1.0)}
                  className="w-6 h-6 rounded hover:bg-studio-surface flex items-center justify-center text-studio-secondary hover:text-studio-text"
                >
                  <Maximize2 className="w-3 h-3" />
                </button>
              </div>

              {/* Mask Operations + Live Coverage % */}
              <div className="ml-auto flex items-center gap-1 shrink-0">
                <span
                  data-testid="inpaint-mask-coverage"
                  className="px-1.5 py-0.5 rounded bg-studio-surface border border-studio-border text-[10.5px] font-mono text-studio-secondary shrink-0"
                  title="当前涂抹遮罩占整图比例"
                >
                  遮罩 {maskCoverage.toFixed(1)}%
                </span>
                <button
                  type="button"
                  data-testid="inpaint-undo-btn"
                  onClick={handleUndoStroke}
                  title="撤销上一笔 (Ctrl+Z)"
                  className="h-7 px-1.5 rounded-md bg-studio-surface hover:bg-studio-hover border border-studio-border text-[11px] text-studio-secondary hover:text-studio-text flex items-center gap-1 shrink-0"
                >
                  <Undo2 className="w-3 h-3" />
                  <span>撤销</span>
                </button>
                <button
                  type="button"
                  data-testid="inpaint-redo-btn"
                  onClick={handleRedoStroke}
                  title="重做笔触 (Ctrl+Y)"
                  className="h-7 px-1.5 rounded-md bg-studio-surface hover:bg-studio-hover border border-studio-border text-[11px] text-studio-secondary hover:text-studio-text flex items-center gap-1 shrink-0"
                >
                  <Redo2 className="w-3 h-3" />
                </button>
                <button
                  type="button"
                  data-testid="inpaint-invert-btn"
                  onClick={handleInvertMask}
                  title="反转涂抹遮罩区域"
                  className="h-7 px-1.5 rounded-md bg-studio-surface hover:bg-studio-hover border border-studio-border text-[11px] text-studio-secondary hover:text-studio-text flex items-center gap-1 shrink-0"
                >
                  <Contrast className="w-3 h-3" />
                  <span>反转</span>
                </button>
                <button
                  type="button"
                  onClick={handleFillAll}
                  title="全图填充遮罩"
                  className="h-7 px-1.5 rounded-md bg-studio-surface hover:bg-studio-hover border border-studio-border text-[11px] text-studio-secondary hover:text-studio-text flex items-center gap-1 shrink-0"
                >
                  <PaintBucket className="w-3 h-3" />
                  <span>全选</span>
                </button>
                <button
                  type="button"
                  onClick={handleClearMask}
                  title="清空遮罩"
                  className="h-7 px-1.5 rounded-md studio-danger-btn text-[11px] flex items-center gap-1 shrink-0"
                >
                  <Trash2 className="w-3 h-3" />
                  <span>清空</span>
                </button>
              </div>
            </div>
            )}

            {/* Center Stage: Either Before/After Split Comparison OR Dual-Canvas Mask Painter */}
            {compareResult && compareResult.image_data_url ? (
              <div
                data-testid="inpaint-compare-view"
                className="flex-1 min-h-0 flex flex-col overflow-hidden studio-dot-grid"
              >
                <div className="flex-1 min-h-0 flex p-4 overflow-auto">
                  <div
                    ref={compareStageRef}
                    onPointerDown={(e) => {
                      draggingSplitRef.current = true;
                      updateSplitFromPointer(e.clientX);
                    }}
                    onPointerMove={(e) => {
                      if (draggingSplitRef.current) updateSplitFromPointer(e.clientX);
                    }}
                    onPointerUp={() => {
                      draggingSplitRef.current = false;
                    }}
                    onPointerLeave={() => {
                      draggingSplitRef.current = false;
                    }}
                    className="m-auto relative rounded-xl overflow-hidden shadow-paper border border-studio-borderStrong shrink-0 cursor-ew-resize select-none"
                    style={{ width: `${compDispW}px`, height: `${compDispH}px` }}
                  >
                    <img
                      src={compareResult.image_data_url}
                      alt="重绘结果"
                      draggable={false}
                      className="block w-full h-full object-contain"
                    />
                    {(compareResult.before_data_url || activeImageSrc) && (
                      <img
                        src={compareResult.before_data_url || activeImageSrc}
                        alt="原图"
                        draggable={false}
                        style={{ clipPath: `inset(0 ${100 - splitPct}% 0 0)` }}
                        className="absolute inset-0 w-full h-full object-contain pointer-events-none"
                      />
                    )}
                    {/* High-Contrast Split Divider (razor-sharp even over pure white manga paper! BB-UX-R1-04) */}
                    {splitPct > 0 && splitPct < 100 && <div
                      style={{ left: `${splitPct}%` }}
                      className="absolute inset-y-0 w-[2px] bg-white shadow-[0_0_0_1px_rgba(0,0,0,0.72),0_2px_10px_rgba(0,0,0,0.45)] pointer-events-none"
                    >
                      <div className="absolute top-1/2 -translate-x-1/2 -translate-y-1/2 w-7 h-7 rounded-full bg-indigo-600 border-2 border-white text-white text-[10px] font-bold flex items-center justify-center shadow-[0_0_0_1px_rgba(0,0,0,0.45),0_4px_12px_rgba(0,0,0,0.4)]">
                        ↔
                      </div>
                    </div>}
                    {splitPct > 0 && <span className="absolute top-2.5 left-2.5 px-2 py-0.5 rounded bg-black/70 text-white text-[10.5px] font-medium pointer-events-none">
                      原图 Before
                    </span>}
                    {splitPct < 100 && <span className="absolute top-2.5 right-2.5 px-2 py-0.5 rounded bg-indigo-600/90 text-white text-[10.5px] font-medium pointer-events-none">
                      重绘结果 After · seed={compareResult.seed}
                    </span>}
                  </div>
                </div>

                {/* Comparison Action Bar */}
                <div className="px-4 py-2.5 border-t border-studio-border bg-studio-panel flex items-center justify-between gap-2 flex-wrap shrink-0">
                  <div data-testid="inpaint-protection-result" role="status" className="flex flex-wrap items-center gap-2 text-[13px] text-studio-text">
                    <span className={`px-2 py-1 rounded font-semibold ${compareResult.outside_mask_max_diff === 0
                      ? 'studio-badge-emerald' : 'studio-badge-amber'}`}>
                      保护区像素偏差: {compareResult.outside_mask_max_diff ?? '未测'}
                    </span>
                    <span>· 重绘选区占比 {compareResult.masked_area_ratio == null ? '未测'
                      : (compareResult.masked_area_ratio * 100).toLocaleString('zh-CN', { maximumFractionDigits: 2 }) + '%'}</span>
                    <span className="text-[12px] text-studio-secondary">
                      {compareResult.width}×{compareResult.height}{compareResult.crop_box ? ' · 局部融合' : ''}
                      {activeKind === 'panel' && ' · 已保存为新版本，关闭将保留'}
                    </span>
                  </div>
                  <div className="flex items-center gap-1.5 flex-wrap">
                    <button
                      type="button"
                      disabled={rollingBack}
                      onClick={() => {
                        if (compareResult.image_data_url) {
                          setActiveImageSrc(compareResult.image_data_url);
                          if (activeKind === 'standalone') setLocalUploadDataUrl(compareResult.image_data_url);
                        }
                        setCompareResult(null);
                        setTool('brush');
                        setStageZoom(1.0);
                        setErrorMsg('');
                      }}
                      className="h-8 px-2.5 rounded-lg bg-studio-surface hover:bg-studio-hover border border-studio-border text-xs font-medium text-studio-text flex items-center gap-1"
                    >
                      <Paintbrush className="w-3.5 h-3.5" />
                      <span>基于结果继续涂抹</span>
                    </button>
                    {((activeKind === 'panel' && onRollbackPanel && rollbackVersion !== null) ||
                      (activeKind === 'standalone' && standaloneHistory.length > 0)) && (
                      <button
                        type="button"
                        data-testid="inpaint-rollback-compare-btn"
                        disabled={rollingBack}
                        onClick={() => void handleRollbackFromCompare()}
                        className="h-8 px-2.5 rounded-lg studio-danger-btn text-xs font-medium flex items-center gap-1"
                      >
                        <RotateCcw className="w-3.5 h-3.5" />
                        <span>{rollingBack ? '正在还原…' : '放弃并保留原图'}</span>
                      </button>
                    )}
                    <button
                      type="button"
                      onClick={handleDownloadResult}
                      className="h-8 px-2.5 rounded-lg bg-studio-surface hover:bg-studio-hover border border-studio-border text-xs font-medium text-studio-text flex items-center gap-1"
                    >
                      <Download className="w-3.5 h-3.5" />
                      <span>下载 PNG</span>
                    </button>
                    <button
                      type="button"
                      data-testid="inpaint-done-btn"
                      disabled={rollingBack}
                      onClick={onClose}
                      className="h-8 px-3.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-medium shadow-sm"
                    >
                      应用此次重绘
                    </button>
                  </div>
                </div>
              </div>
            ) : (
              <div
                ref={paintViewportRef}
                data-testid="inpaint-paint-viewport"
                onWheel={handleStageWheel}
                className="flex-1 min-h-0 flex p-4 overflow-auto studio-scroll studio-dot-grid"
              >
                {!activeImageSrc ? (
                  <button
                    type="button"
                    onClick={() => uploadInputRef.current?.click()}
                    className={`m-auto w-full max-w-md rounded-2xl border-2 border-dashed p-10 flex flex-col items-center justify-center gap-3 text-center transition ${
                      dragOver
                        ? 'border-indigo-500 bg-indigo-500/10'
                        : 'border-studio-borderStrong bg-studio-panel/70 hover:border-indigo-500/60'
                    }`}
                  >
                    <div className="w-12 h-12 rounded-2xl studio-badge-indigo flex items-center justify-center">
                      <ImageIcon className="w-6 h-6" />
                    </div>
                    <div className="text-sm font-semibold text-studio-text">
                      拖放任意图像到此处，或点击上传
                    </div>
                    <p className="text-xs text-studio-muted leading-relaxed">
                      支持 PNG / JPG / WebP，或在顶部下拉框直接选择项目分格、角色设定图、场景设定图与成品页进行局部重绘
                    </p>
                  </button>
                ) : (
                  <div
                    data-testid="inpaint-canvas-frame"
                    className="m-auto relative rounded-lg overflow-hidden shadow-paper border border-studio-borderStrong shrink-0"
                    style={{
                      width: `${paintDispW}px`,
                      height: `${paintDispH}px`,
                    }}
                  >
                    <canvas ref={baseCanvasRef} className="block w-full h-full" />
                    {imageLoading && (
                      <div className="absolute inset-0 bg-studio-app/75 backdrop-blur-[1px] flex items-center justify-center gap-2 text-xs text-studio-secondary pointer-events-none z-10">
                        <Loader2 className="w-4 h-4 animate-spin studio-accent-text" />
                        <span>正在加载图像…</span>
                      </div>
                    )}
                    <canvas
                      ref={maskCanvasRef}
                      data-testid="inpaint-mask-canvas"
                      onPointerDown={onPointerDown}
                      onPointerMove={onPointerMove}
                      onPointerUp={onPointerUp}
                      onPointerCancel={onPointerUp}
                      onPointerLeave={() => {
                        onPointerUp();
                        setCursorState((c) => ({ ...c, visible: false }));
                      }}
                      style={{ opacity: maskHidden ? 0 : maskOpacity }}
                      className={`absolute inset-0 w-full h-full touch-none ${
                        isPanning
                          ? 'cursor-grabbing'
                          : tool === 'pan' || spaceHeld
                            ? 'cursor-grab'
                            : tool === 'rect'
                              ? 'cursor-crosshair'
                              : 'cursor-none'
                      }`}
                    />
                    {/* Live Rectangle Marquee Preview */}
                    {rectPreview && (
                      <div
                        className="pointer-events-none absolute border-2 border-dashed border-white bg-indigo-500/25"
                        style={{
                          left: rectPreview.x,
                          top: rectPreview.y,
                          width: rectPreview.w,
                          height: rectPreview.h,
                        }}
                      />
                    )}
                    {/* Live Circular Brush Cursor (hidden during pan/space/rect!) */}
                    {cursorState.visible && tool !== 'rect' && tool !== 'pan' && !spaceHeld && (
                      <div
                        className="pointer-events-none absolute rounded-full -translate-x-1/2 -translate-y-1/2 shadow-sm"
                        style={{
                          left: cursorState.x,
                          top: cursorState.y,
                          width: Math.max(8, brushSize * cursorState.scale),
                          height: Math.max(8, brushSize * cursorState.scale),
                          border:
                            tool === 'eraser'
                              ? '2px dashed #38bdf8'
                              : `2px solid ${activeMaskColor.hex}`,
                          backgroundColor:
                            tool === 'eraser'
                              ? 'rgba(56, 189, 248, 0.14)'
                              : `${activeMaskColor.hex}24`,
                        }}
                      />
                    )}
                  </div>
                )}
              </div>
            )}
          </div>

          {/* Right Panel: 2-Tab Pro Redraw & Custom Parameters */}
          <div className="w-full lg:w-[392px] shrink-0 flex flex-col bg-studio-panel min-h-0">
            {/* 2 Clean Tabs */}
            <div className="h-10 px-3 border-b border-studio-border flex items-center gap-1.5 shrink-0">
              <button
                type="button"
                data-testid="inpaint-tab-mask"
                onClick={() => setRightTab('mask')}
                className={`flex-1 h-7 rounded-md text-xs font-medium flex items-center justify-center gap-1.5 transition ${
                  rightTab === 'mask'
                    ? 'bg-indigo-600 text-white shadow-sm'
                    : 'bg-studio-surface text-studio-secondary hover:text-studio-text'
                }`}
              >
                <Paintbrush className="w-3.5 h-3.5" />
                <span>指令与遮罩</span>
              </button>
              <button
                type="button"
                data-testid="inpaint-tab-params"
                onClick={() => setRightTab('params')}
                className={`flex-1 h-7 rounded-md text-xs font-medium flex items-center justify-center gap-1.5 transition ${
                  rightTab === 'params'
                    ? 'bg-indigo-600 text-white shadow-sm'
                    : 'bg-studio-surface text-studio-secondary hover:text-studio-text'
                }`}
              >
                <Sliders className="w-3.5 h-3.5" />
                <span>重绘参数与模型</span>
              </button>
            </div>

            {/* Scrollable Body */}
            <div className="flex-1 min-h-0 overflow-y-auto studio-scroll p-3.5 space-y-3.5">
              {rightTab === 'mask' ? (
                <>
                  {/* Primary Clean Localized Instruction */}
                  <div className="space-y-1.5">
                    <label className="text-xs font-semibold text-studio-text flex items-center justify-between">
                      <span>局部修改指令（仅作用于遮罩区域）</span>
                      <span className="text-[10.5px] font-normal text-studio-muted">支持中/英自然语言</span>
                    </label>
                    <textarea
                      rows={3}
                      data-testid="inpaint-local-instruction"
                      value={localInstruction}
                      onChange={(e) => setLocalInstruction(e.target.value)}
                      placeholder="例如：将人物改为微笑表情 / 去掉背景多余路人 / 修复右手手指细节 / 更换成黑色长外套…"
                      className="studio-input w-full p-2.5 text-xs leading-relaxed resize-none"
                    />
                  </div>

                  {/* Mask & Blend Controls */}
                  <div className="rounded-xl bg-studio-surface/75 border border-studio-border p-3 space-y-3">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-[11px] font-semibold text-studio-secondary">重绘强度快捷预设</span>
                      <span className="text-[10px] text-studio-muted">
                        {studioMode === 'easy' ? '小白直接点选即可' : '一键联动重绘幅度'}
                      </span>
                    </div>

                    <div className="grid grid-cols-3 gap-1.5">
                      {(
                        [
                          { label: '轻微修补', val: 0.42, tip: '保持原画结构，仅修正小瑕疵' },
                          { label: '换表情动作', val: 0.68, tip: '自然改变五官表情或局部手势' },
                          { label: '彻底重绘', val: 0.88, tip: '完全重画遮罩区域内容' },
                        ] as const
                      ).map((preset) => {
                        const active = Math.abs(denoise - preset.val) < 0.05;
                        return (
                          <button
                            key={preset.label}
                            type="button"
                            title={preset.tip}
                            data-testid={`inpaint-strength-preset-${preset.val}`}
                            onClick={() => setDenoise(preset.val)}
                            className={`h-8 rounded-lg border text-[11px] font-medium transition ${
                              active
                                ? 'bg-indigo-600 border-indigo-500 text-white shadow-sm'
                                : 'bg-studio-panel hover:bg-studio-hover border-studio-border text-studio-secondary hover:text-studio-text'
                            }`}
                          >
                            {preset.label}
                          </button>
                        );
                      })}
                    </div>

                    <div className="space-y-1">
                      <div className="flex items-center justify-between text-[11px]">
                        <span className="text-studio-muted">重绘幅度 Denoise</span>
                        <input
                          type="number"
                          data-testid="inpaint-denoise-input"
                          min={0.05}
                          max={1.0}
                          step={0.01}
                          value={denoise}
                          onChange={(e) => {
                            const v = parseFloat(e.target.value);
                            if (Number.isFinite(v)) setDenoise(Math.max(0.05, Math.min(1.0, Math.round(v * 100) / 100)));
                          }}
                          className="studio-input w-16 h-6 px-1.5 text-[11px] font-mono text-right studio-accent-text font-semibold"
                        />
                      </div>
                      <input
                        type="range"
                        data-testid="inpaint-denoise-range"
                        min={0.05}
                        max={1.0}
                        step={0.01}
                        value={denoise}
                        onChange={(e) => setDenoise(parseFloat(e.target.value))}
                        className="studio-range w-full"
                      />
                    </div>

                    <div className="space-y-1">
                      <div className="flex justify-between text-[11px]">
                        <span className="text-studio-muted">边缘羽化半径 Feather</span>
                        <span className="font-mono font-semibold studio-accent-text">{featherRadius}px</span>
                      </div>
                      <input
                        type="range"
                        min={0}
                        max={32}
                        step={1}
                        value={featherRadius}
                        onChange={(e) => setFeatherRadius(parseInt(e.target.value, 10))}
                        className="studio-range w-full"
                      />
                    </div>

                    <div className="space-y-1">
                      <div className="flex justify-between text-[11px]">
                        <span className="text-studio-muted">遮罩外扩 GrowMask (ComfyUI)</span>
                        <span className="font-mono font-semibold studio-accent-text">{maskExpand}px</span>
                      </div>
                      <input
                        type="range"
                        data-testid="inpaint-mask-expand"
                        min={0}
                        max={64}
                        step={2}
                        value={maskExpand}
                        onChange={(e) => setMaskExpand(parseInt(e.target.value, 10))}
                        className="studio-range w-full"
                      />
                    </div>

                    <div className="space-y-1">
                      <div className="flex justify-between text-[11px]">
                        <span className="text-studio-muted">遮罩预览透明度</span>
                        <span className="font-mono text-studio-secondary">{Math.round(maskOpacity * 100)}%</span>
                      </div>
                      <input
                        type="range"
                        min={0.2}
                        max={1.0}
                        step={0.05}
                        value={maskOpacity}
                        onChange={(e) => setMaskOpacity(parseFloat(e.target.value))}
                        className="studio-range w-full"
                      />
                    </div>
                  </div>

                  {/* Crop-Only High-Detail Inpaint */}
                  <div className="rounded-xl bg-studio-surface/75 border border-studio-border p-3 space-y-2.5">
                    <label className="flex items-center justify-between gap-2 cursor-pointer">
                      <div className="flex items-center gap-2 min-w-0">
                        <Crop className="w-4 h-4 studio-accent-text shrink-0" />
                        <div>
                          <div className="text-xs font-medium text-studio-text">局部裁切高清重绘 (Crop-Only)</div>
                          <div className="text-[10.5px] text-studio-muted">
                            仅裁切遮罩附近区域放大重绘后无痕贴回，适合修脸/修手
                          </div>
                        </div>
                      </div>
                      <input
                        type="checkbox"
                        data-testid="inpaint-crop-only-toggle"
                        checked={cropOnly}
                        onChange={(e) => setCropOnly(e.target.checked)}
                        className="w-4 h-4 accent-indigo-500 rounded shrink-0"
                      />
                    </label>
                    {cropOnly && (
                      <div className="space-y-1 pt-1 border-t border-studio-border">
                        <div className="flex justify-between text-[11px]">
                          <span className="text-studio-muted">裁切上下文留白 Padding</span>
                          <span className="font-mono font-semibold studio-accent-text">{cropPadding}px</span>
                        </div>
                        <input
                          type="range"
                          min={16}
                          max={256}
                          step={8}
                          value={cropPadding}
                          onChange={(e) => setCropPadding(parseInt(e.target.value, 10))}
                          className="studio-range w-full"
                        />
                      </div>
                    )}
                  </div>

                  {/* Collapsible Base Positive + Negative Prompt */}
                  <div className="rounded-xl bg-studio-surface/60 border border-studio-border overflow-hidden">
                    <button
                      type="button"
                      onClick={() => setShowBasePrompt((v) => !v)}
                      className="w-full px-3 py-2 flex items-center justify-between text-[11.5px] font-medium text-studio-secondary hover:text-studio-text"
                    >
                      <span>底图完整提示词与负向提示词（高级）</span>
                      {showBasePrompt ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronRight className="w-3.5 h-3.5" />}
                    </button>
                    {showBasePrompt && (
                      <div className="px-3 pb-3 space-y-2 border-t border-studio-border pt-2">
                        <div>
                          <label className="text-[10.5px] text-studio-muted block mb-1">底图正向提示词</label>
                          <textarea
                            rows={3}
                            value={basePrompt}
                            onChange={(e) => setBasePrompt(e.target.value)}
                            className="studio-input w-full p-2 text-[11px] font-mono leading-relaxed resize-y"
                          />
                        </div>
                        <div>
                          <label className="text-[10.5px] text-studio-muted block mb-1">负向提示词 Negative</label>
                          <textarea
                            rows={2}
                            value={negative}
                            onChange={(e) => setNegative(e.target.value)}
                            className="studio-input w-full p-2 text-[11px] font-mono leading-relaxed resize-none"
                          />
                        </div>
                      </div>
                    )}
                  </div>
                </>
              ) : (
                <>
                  {/* TAB 2: Full Custom Model, Architecture, LoRA Stack, Sampler, Steps, CFG, Seed & Size */}
                  <div className="space-y-1.5">
                    <label className="text-[11px] font-semibold text-studio-secondary">重绘后端</label>
                    <div className="grid grid-cols-2 gap-1 bg-studio-surface p-1 rounded-lg border border-studio-border">
                      {(
                        [
                          { id: 'comfyui', label: '本地 ComfyUI' },
                          { id: 'external_api', label: '外部生图 API' },
                        ] as { id: ProviderId; label: string }[]
                      ).map((p) => (
                        <button
                          key={p.id}
                          type="button"
                          onClick={() => handleSwitchProvider(p.id)}
                          className={`h-7 rounded-md text-[11.5px] font-medium transition ${
                            provider === p.id
                              ? 'bg-indigo-600 text-white shadow-sm'
                              : 'text-studio-secondary hover:text-studio-text'
                          }`}
                        >
                          {p.label}
                        </button>
                      ))}
                    </div>
                  </div>

                  {provider === 'comfyui' && (
                    <>
                      {/* Architecture + 2x2 Quick Presets */}
                      <div className="space-y-1.5">
                        <label className="text-[11px] font-semibold text-studio-secondary">ComfyUI 模型架构</label>
                        <select
                          data-testid="inpaint-architecture-select"
                          value={architecture}
                          onChange={(e) => handleSwitchArchitecture(e.target.value as ComfyArchitecture)}
                          className="studio-select w-full h-8 px-2 text-xs"
                        >
                          {architectures.map((a) => (
                            <option key={a.id} value={a.id}>
                              {a.label}
                            </option>
                          ))}
                        </select>
                      </div>

                      {backends?.comfyui.presets && backends.comfyui.presets.length > 0 && (
                        <div className="grid grid-cols-2 gap-1.5">
                          {backends.comfyui.presets.slice(0, 4).map((pr) => (
                            <button
                              key={pr.id}
                              type="button"
                              title={pr.label}
                              onClick={() => applyComfyPreset(pr.id)}
                              className="h-7 px-2 rounded-md bg-studio-surface hover:bg-studio-hover border border-studio-border text-[11px] font-medium text-studio-secondary hover:text-studio-text truncate text-left transition"
                            >
                              {shortComfyPresetLabel(pr.id, pr.label)}
                            </button>
                          ))}
                        </div>
                      )}

                      {/* Model Selector */}
                      <div className="space-y-1">
                        <label className="text-[11px] font-semibold text-studio-secondary">主模型 (UNET / Checkpoint)</label>
                        <select
                          data-testid="inpaint-model-select"
                          value={model}
                          onChange={(e) => setModel(e.target.value)}
                          className="studio-select w-full h-8 px-2 text-xs font-mono"
                        >
                          {!backends?.comfyui.models.includes(model) && model && (
                            <option value={model}>{model}</option>
                          )}
                          {(backends?.comfyui.models || ['oneObsessionBranch_matureAnimaV1.safetensors']).map((m) => (
                            <option key={m} value={m}>
                              {m}
                            </option>
                          ))}
                        </select>
                      </div>

                      {/* Optional CLIP / VAE */}
                      <div className="rounded-lg bg-studio-surface/60 border border-studio-border overflow-hidden">
                        <button
                          type="button"
                          onClick={() => setShowClipVae((v) => !v)}
                          className="w-full px-2.5 py-1.5 flex items-center justify-between text-[11px] text-studio-secondary hover:text-studio-text"
                        >
                          <span>CLIP / VAE 覆盖（可选）</span>
                          {showClipVae ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronRight className="w-3.5 h-3.5" />}
                        </button>
                        {showClipVae && (
                          <div className="px-2.5 pb-2.5 pt-1.5 space-y-2 border-t border-studio-border">
                            <select
                              value={clipName}
                              onChange={(e) => setClipName(e.target.value)}
                              className="studio-select w-full h-7 px-2 text-[11px] font-mono"
                            >
                              <option value="">默认 CLIP</option>
                              {(backends?.comfyui.clips || []).map((c) => (
                                <option key={c} value={c}>
                                  {c}
                                </option>
                              ))}
                            </select>
                            <select
                              value={vaeName}
                              onChange={(e) => setVaeName(e.target.value)}
                              className="studio-select w-full h-7 px-2 text-[11px] font-mono"
                            >
                              <option value="">默认 VAE</option>
                              {(backends?.comfyui.vaes || []).map((v) => (
                                <option key={v} value={v}>
                                  {v}
                                </option>
                              ))}
                            </select>
                          </div>
                        )}
                      </div>

                      {/* Multi-LoRA Stack Manager */}
                      <div className="rounded-xl bg-studio-surface/75 border border-studio-border p-2.5 space-y-2">
                        <div className="flex items-center justify-between">
                          <span className="text-[11px] font-semibold text-studio-secondary flex items-center gap-1">
                            <Layers className="w-3.5 h-3.5 studio-accent-text" />
                            <span>LoRA 挂载栈 ({activeLorasCount})</span>
                          </span>
                        </div>
                        <div className="flex gap-1.5">
                          <select
                            value={loraToAdd || backends?.comfyui.loras[0]?.name || ''}
                            onChange={(e) => setLoraToAdd(e.target.value)}
                            className="studio-select flex-1 h-7 px-2 text-[11px] font-mono min-w-0"
                          >
                            {(backends?.comfyui.loras || []).length === 0 ? (
                              <option value="">未检测到本地 LoRA</option>
                            ) : (
                              (backends?.comfyui.loras || []).map((l) => (
                                <option key={l.name} value={l.name}>
                                  {l.family ? `[${l.family}] ` : ''}
                                  {l.display_name || l.name}
                                </option>
                              ))
                            )}
                          </select>
                          <button
                            type="button"
                            data-testid="inpaint-lora-add-btn"
                            onClick={handleAddLora}
                            className="h-7 px-2 rounded-md studio-soft-indigo-btn text-[11px] font-medium flex items-center gap-0.5 shrink-0"
                          >
                            <Plus className="w-3 h-3" />
                            <span>挂载</span>
                          </button>
                        </div>

                        {loras.length > 0 && (
                          <div className="space-y-1.5 pt-1">
                            {loras.map((lora, idx) => {
                              const { folder, stem } = parseLoraLabel(lora.name);
                              return (
                                <div
                                  key={`${lora.name}-${idx}`}
                                  className="rounded-lg bg-studio-panel border border-studio-border p-2 space-y-1.5"
                                >
                                  <div className="flex items-center gap-1.5 min-w-0">
                                    <input
                                      type="checkbox"
                                      checked={lora.enabled !== false}
                                      onChange={(e) =>
                                        setLoras((prev) =>
                                          prev.map((x, i) => (i === idx ? { ...x, enabled: e.target.checked } : x)),
                                        )
                                      }
                                      className="accent-indigo-500"
                                    />
                                    {folder && (
                                      <span className="px-1 py-0.5 rounded studio-badge-indigo text-[9.5px] shrink-0">
                                        {folder}
                                      </span>
                                    )}
                                    <span title={lora.name} className="text-[11px] font-mono text-studio-text truncate flex-1">
                                      {stem}
                                    </span>
                                    <button
                                      type="button"
                                      onClick={() => setLoras((prev) => prev.filter((_, i) => i !== idx))}
                                      className="text-studio-muted hover:text-rose-500"
                                    >
                                      <Trash2 className="w-3 h-3" />
                                    </button>
                                  </div>
                                  <div className="flex items-center gap-2">
                                    <input
                                      type="range"
                                      min={-2}
                                      max={2}
                                      step={0.05}
                                      value={lora.strength}
                                      onChange={(e) =>
                                        setLoras((prev) =>
                                          prev.map((x, i) =>
                                            i === idx ? { ...x, strength: parseFloat(e.target.value) } : x,
                                          ),
                                        )
                                      }
                                      className="studio-range flex-1"
                                    />
                                    <input
                                      type="number"
                                      step={0.05}
                                      value={lora.strength}
                                      onChange={(e) =>
                                        setLoras((prev) =>
                                          prev.map((x, i) =>
                                            i === idx ? { ...x, strength: parseFloat(e.target.value) || 0 } : x,
                                          ),
                                        )
                                      }
                                      className="studio-input w-[68px] h-6 px-1.5 text-[11px] font-mono text-right"
                                    />
                                  </div>
                                </div>
                              );
                            })}
                          </div>
                        )}
                      </div>

                      {/* Sampling & Resolution Parameters */}
                      <div className="rounded-xl bg-studio-surface/75 border border-studio-border p-2.5 space-y-2.5">
                        <div className="text-[11px] font-semibold text-studio-secondary">采样与画幅参数</div>
                        <div className="grid grid-cols-2 gap-2">
                          <div>
                            <label className="text-[10.5px] text-studio-muted block mb-1">步数 Steps</label>
                            <input
                              type="number"
                              data-testid="inpaint-steps-input"
                              min={1}
                              max={100}
                              value={steps}
                              onChange={(e) => setSteps(parseInt(e.target.value, 10) || 28)}
                              className="studio-input w-full h-7 px-2 text-xs font-mono"
                            />
                          </div>
                          <div>
                            <label className="text-[10.5px] text-studio-muted block mb-1">引导强度 CFG</label>
                            <input
                              type="number"
                              data-testid="inpaint-cfg-input"
                              step={0.5}
                              min={0.5}
                              max={30}
                              value={cfg}
                              onChange={(e) => setCfg(parseFloat(e.target.value) || 4.5)}
                              className="studio-input w-full h-7 px-2 text-xs font-mono"
                            />
                          </div>
                        </div>

                        <div className="grid grid-cols-2 gap-2">
                          <div>
                            <label className="text-[10.5px] text-studio-muted block mb-1">采样器 Sampler</label>
                            <select
                              value={samplerName}
                              onChange={(e) => setSamplerName(e.target.value)}
                              className="studio-select w-full h-7 px-2 text-[11px] font-mono"
                            >
                              {(backends?.comfyui.samplers || ['er_sde', 'euler', 'dpmpp_2m']).map((s) => (
                                <option key={s} value={s}>
                                  {s}
                                </option>
                              ))}
                            </select>
                          </div>
                          <div>
                            <label className="text-[10.5px] text-studio-muted block mb-1">调度器 Scheduler</label>
                            <select
                              value={scheduler}
                              onChange={(e) => setScheduler(e.target.value)}
                              className="studio-select w-full h-7 px-2 text-[11px] font-mono"
                            >
                              {(backends?.comfyui.schedulers || ['simple', 'normal', 'karras', 'beta']).map((s) => (
                                <option key={s} value={s}>
                                  {s}
                                </option>
                              ))}
                            </select>
                          </div>
                        </div>

                        <div>
                          <label className="text-[10.5px] text-studio-muted block mb-1">种子 Seed (-1 为随机)</label>
                          <div className="flex gap-1.5">
                            <input
                              type="text"
                              inputMode="numeric"
                              data-testid="inpaint-seed-input"
                              value={seedInput}
                              onChange={(e) => {
                                const raw = e.target.value;
                                setSeedInput(raw);
                                const trimmed = raw.trim();
                                if (trimmed === '' || trimmed === '-') {
                                  setSeed(-1);
                                } else {
                                  const parsed = parseInt(trimmed, 10);
                                  if (Number.isFinite(parsed)) setSeed(parsed);
                                }
                              }}
                              onBlur={() => {
                                const trimmed = seedInput.trim();
                                const parsed = parseInt(trimmed, 10);
                                if (!trimmed || !Number.isFinite(parsed)) {
                                  setSeed(-1);
                                  setSeedInput('-1');
                                } else {
                                  setSeed(parsed);
                                  setSeedInput(String(parsed));
                                }
                              }}
                              className="studio-input flex-1 h-7 px-2 text-xs font-mono"
                            />
                            <button
                              type="button"
                              title="随机种子"
                              onClick={() => {
                                const rnd = Math.floor(Math.random() * 2147483647);
                                setSeed(rnd);
                                setSeedInput(String(rnd));
                              }}
                              className="h-7 px-2 rounded-md bg-studio-panel border border-studio-border hover:bg-studio-hover text-studio-secondary"
                            >
                              <Dices className="w-3.5 h-3.5" />
                            </button>
                          </div>
                        </div>

                        <label className="flex items-center justify-between text-[11px] text-studio-text cursor-pointer pt-1 border-t border-studio-border">
                          <span>保持原图分辨率 ({imgDims.w}×{imgDims.h})</span>
                          <input
                            type="checkbox"
                            data-testid="inpaint-keep-size-toggle"
                            checked={keepOriginalSize}
                            onChange={(e) => {
                              const nextKeep = e.target.checked;
                              setKeepOriginalSize(nextKeep);
                              if (nextKeep) {
                                setWidth(Math.max(256, Math.round(imgDims.w / 16) * 16));
                                setHeight(Math.max(256, Math.round(imgDims.h / 16) * 16));
                              }
                            }}
                            className="accent-indigo-500"
                          />
                        </label>
                        {!keepOriginalSize && (
                          <div className="grid grid-cols-2 gap-2">
                            <div>
                              <label className="text-[10.5px] text-studio-muted block mb-1">宽度 Width</label>
                              <input
                                type="number"
                                step={64}
                                value={width}
                                onChange={(e) => setWidth(parseInt(e.target.value, 10) || 1024)}
                                className="studio-input w-full h-7 px-2 text-xs font-mono"
                              />
                            </div>
                            <div>
                              <label className="text-[10.5px] text-studio-muted block mb-1">高度 Height</label>
                              <input
                                type="number"
                                step={64}
                                value={height}
                                onChange={(e) => setHeight(parseInt(e.target.value, 10) || 1024)}
                                className="studio-input w-full h-7 px-2 text-xs font-mono"
                              />
                            </div>
                          </div>
                        )}
                      </div>
                    </>
                  )}

                  {provider === 'external_api' && (
                    <div className="rounded-xl bg-studio-surface/75 border border-studio-border p-3 space-y-2">
                      <select
                        data-testid="inpaint-api-type-select"
                        value={apiType}
                        onChange={(e) => {
                          const nextType = e.target.value as 'nano_banana' | 'openai_compat';
                          setApiType(nextType);
                          const list =
                            nextType === 'openai_compat'
                              ? backends?.external_api.openai_models || []
                              : backends?.external_api.nano_banana_models || [];
                          setModel(
                            list[0]?.id ||
                              (nextType === 'openai_compat' ? 'gpt-image-1' : 'gemini-3.1-flash-image'),
                          );
                        }}
                        className="studio-select w-full h-7 px-2 text-xs"
                      >
                        <option value="nano_banana">Gemini / Nano Banana API</option>
                        <option value="openai_compat">OpenAI 兼容 Images API</option>
                      </select>
                      {apiType === 'nano_banana' && (
                        <select
                          value={apiProtocol}
                          onChange={(e) => setApiProtocol(e.target.value)}
                          className="studio-select w-full h-7 px-2 text-[11px]"
                        >
                          <option value="interactions">协议：Gemini Interactions API</option>
                          <option value="generate_content">协议：Gemini GenerateContent</option>
                          <option value="vertex_ai">协议：Vertex AI</option>
                          <option value="openai_compat">协议：OpenAI 兼容网关</option>
                        </select>
                      )}
                      <select
                        value={model}
                        onChange={(e) => setModel(e.target.value)}
                        className="studio-select w-full h-7 px-2 text-xs font-mono"
                      >
                        {(apiType === 'openai_compat'
                          ? backends?.external_api.openai_models || []
                          : backends?.external_api.nano_banana_models || []
                        ).map((m) => (
                          <option key={m.id} value={m.id}>
                            {m.label}
                          </option>
                        ))}
                      </select>
                      <input
                        type="text"
                        value={baseUrl}
                        onChange={(e) => setBaseUrl(e.target.value)}
                        placeholder="Base URL（留空使用官方默认地址）"
                        className="studio-input w-full h-7 px-2 text-xs font-mono"
                      />
                      <input
                        type="password"
                        value={apiKey}
                        onChange={(e) => setApiKey(e.target.value)}
                        placeholder="API Key（留空自动读取环境变量）"
                        className="studio-input w-full h-7 px-2 text-xs font-mono"
                      />
                    </div>
                  )}
                </>
              )}

              {provider === 'comfyui' && backends && !backends.comfyui.online && (
                <div
                  data-testid="inpaint-comfy-offline-banner"
                  className="p-2.5 rounded-lg studio-badge-amber text-[11px] space-y-1.5"
                >
                  <div className="flex items-center gap-1.5 font-semibold">
                    <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
                    <span>ComfyUI 当前未连接</span>
                  </div>
                  <div className="opacity-90 leading-relaxed">
                    请启动本地 ComfyUI 服务后重新检测，或一键切换至「外部生图 API」。
                  </div>
                  <div className="flex items-center gap-1.5 pt-0.5">
                    {onRefreshBackends && (
                      <button
                        type="button"
                        onClick={() => void onRefreshBackends()}
                        className="h-6 px-2 rounded bg-studio-panel border border-studio-border text-studio-text text-[10.5px] font-medium flex items-center gap-1 hover:bg-studio-hover"
                      >
                        <RefreshCw className="w-3 h-3" />
                        <span>重新检测</span>
                      </button>
                    )}
                    <button
                      type="button"
                      onClick={() => handleSwitchProvider('external_api')}
                      className="h-6 px-2 rounded bg-indigo-600 text-white text-[10.5px] font-medium hover:bg-indigo-500"
                    >
                      切换至外部 API
                    </button>
                  </div>
                </div>
              )}

              {errorMsg && <div className="p-2.5 rounded-lg studio-error-banner text-xs">{errorMsg}</div>}
            </div>

            {/* Sticky Footer with Clean Non-Truncating Parameter Summary Chip + Submit CTA (disabled/contextual in Compare Mode!) */}
            <div className="p-3 border-t border-studio-border bg-studio-panel space-y-2 shrink-0">
              <div className="px-2.5 py-1.5 rounded-lg bg-studio-surface border border-studio-border text-[10.5px] font-mono text-studio-secondary flex items-center justify-between gap-2">
                <span className="truncate">
                  {provider === 'comfyui'
                    ? `ComfyUI (${architecture}) · ${steps}步 · CFG ${cfg} · D=${denoise.toFixed(2)}`
                    : `${formatProviderLabel(provider)} · D=${denoise.toFixed(2)} · 羽化 ${featherRadius}px`}
                </span>
                <span className="shrink-0 text-studio-muted">
                  {provider === 'comfyui'
                    ? `LoRA×${activeLorasCount}${cropOnly ? ' · Crop' : ''}`
                    : cropOnly
                      ? 'Crop'
                      : ''}
                </span>
              </div>
              {compareResult && compareResult.image_data_url ? (
                <button
                  type="button"
                  disabled={rollingBack}
                  onClick={onClose}
                  className="w-full h-9 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-semibold flex items-center justify-center gap-1.5 shadow-sm transition"
                >
                  <span>应用此次重绘并关闭</span>
                </button>
              ) : (
                <button
                  type="button"
                  data-testid="inpaint-submit-btn"
                  disabled={submitting || !activeImageSrc}
                  onClick={() => void handleRunInpaint()}
                  className="w-full h-9 rounded-lg bg-gradient-to-r from-rose-600 to-indigo-600 hover:from-rose-500 hover:to-indigo-500 text-white text-xs font-semibold flex items-center justify-center gap-1.5 shadow-sm disabled:opacity-50 transition"
                >
                  {submitting ? <Loader2 className="w-4 h-4 animate-spin" /> : <Sparkles className="w-4 h-4" />}
                  <span>{submitting ? '正在局部重绘并无痕融合…' : '执行局部重绘并无痕融合'}</span>
                </button>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
