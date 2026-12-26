import { confirmLanguageUse } from '../utils/languageQuality';
import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Check,
  ChevronDown,
  ChevronUp,
  Clapperboard,
  Cloud,
  Download,
  FileText,
  Film,
  FolderOpen,
  Loader2,
  Mic,
  Music,
  Sparkles,
  Volume2,
} from 'lucide-react';
import {
  hasDesktopBridge,
  openInExplorerNative,
  pickBgmFileNative,
  studioApi,
} from '../api/client';
import { GflowBeatUpgradePanel } from './GflowBeatUpgradePanel';
import { LiquidTabs } from './LiquidTabs';
import { LANG_META_FALLBACK } from './LocalizationModal';
import {
  BgmWaveOrb,
  DEFAULT_BGM_PRESETS,
  DEFAULT_COMIC_SFX_CATALOG,
  SfxSoundboardCard,
  SpatialExportReveal,
  playSuccessAura,
  type BgmPresetItem,
  type ComicSfxCueItem,
} from './spatial2100';
import type {
  AnimaticCloudClip,
  AnimaticMp4JobResult,
  AnimaticVoiceAssignment,
  AnimaticVoiceCatalogItem,
  JobState,
  LivingPanelEntry,
  ProjectDetail,
} from '../types/studio';

interface AnimaticVideoStudioCardProps {
  project: ProjectDetail;
  currentPage: number;
  exportLang: string;
  onChangeExportLang: (lang: string) => void;
  onToast: (msg: string, kind?: 'info' | 'success' | 'error') => void;
}

const FALLBACK_VOICE_CATALOG: Record<string, AnimaticVoiceCatalogItem[]> = {
  zh: [
    { id: 'zh-CN-YunjianNeural', name: '云健 · 旁白/沉稳长辈', gender: 'Male' },
    { id: 'zh-CN-YunxiNeural', name: '云希 · 青年男主', gender: 'Male' },
    { id: 'zh-CN-YunxiaNeural', name: '云夏 · 少年清朗', gender: 'Male' },
    { id: 'zh-CN-XiaoxiaoNeural', name: '晓晓 · 温柔女主', gender: 'Female' },
    { id: 'zh-CN-XiaoyiNeural', name: '晓伊 · 灵动少女/AI', gender: 'Female' },
    { id: 'zh-CN-YunyangNeural', name: '云扬 · 干练/权威男声', gender: 'Male' },
  ],
  en: [
    { id: 'en-US-AndrewNeural', name: 'Andrew · Warm Narrator', gender: 'Male' },
    { id: 'en-US-ChristopherNeural', name: 'Christopher · Male Lead', gender: 'Male' },
    { id: 'en-US-JennyNeural', name: 'Jenny · Female Lead', gender: 'Female' },
    { id: 'en-US-AriaNeural', name: 'Aria · Expressive', gender: 'Female' },
  ],
  ja: [
    { id: 'ja-JP-KeitaNeural', name: 'Keita · 青年男声', gender: 'Male' },
    { id: 'ja-JP-NanamiNeural', name: 'Nanami · 温柔女声', gender: 'Female' },
  ],
  ko: [
    { id: 'ko-KR-InJoonNeural', name: 'InJoon · 男声', gender: 'Male' },
    { id: 'ko-KR-SunHiNeural', name: 'SunHi · 女声', gender: 'Female' },
  ],
};

const RATE_OPTIONS = [
  { value: '-10%', label: '0.9x (-10%)' },
  { value: '+0%', label: '1.0x (标准)' },
  { value: '+10%', label: '1.1x (+10%)' },
  { value: '+20%', label: '1.2x (+20%)' },
];

type ExportScopeMode = 'preview3' | 'current' | 'all' | 'custom';

function extractMp4Result(job: JobState | null): AnimaticMp4JobResult | null {
  if (!job) return null;
  const r = (job.result || {}) as Record<string, unknown>;
  const mp4Url = (job.mp4_url || r.mp4_url || r.video_url) as string | undefined;
  if (!mp4Url) return null;
  return {
    mp4_url: mp4Url,
    mp4_path: (job.mp4_path || r.mp4_path || r.video_path) as string | undefined,
    srt_url: (job.srt_url || r.srt_url) as string | undefined,
    srt_path: (job.srt_path || r.srt_path) as string | undefined,
    filename: r.filename as string | undefined,
    duration_sec:
      typeof job.duration_sec === 'number'
        ? job.duration_sec
        : typeof r.duration_sec === 'number'
          ? r.duration_sec
          : undefined,
    total_beats:
      typeof job.total_beats === 'number'
        ? job.total_beats
        : typeof r.total_beats === 'number'
          ? r.total_beats
          : undefined,
    file_size_bytes:
      typeof job.mp4_size_bytes === 'number'
        ? job.mp4_size_bytes
        : typeof r.mp4_size_bytes === 'number'
          ? r.mp4_size_bytes
          : typeof r.file_size_bytes === 'number'
            ? r.file_size_bytes
            : undefined,
    aspect: r.aspect as string | undefined,
    lang: r.lang as string | undefined,
  };
}

export const AnimaticVideoStudioCard: React.FC<AnimaticVideoStudioCardProps> = ({
  project,
  currentPage,
  exportLang,
  onChangeExportLang,
  onToast,
}) => {
  const totalPages = Math.max(1, project.pages.length || 1);
  const [renderMode, setRenderMode] = useState<'living_manga' | 'panel_cinematic'>('living_manga');
  const [autoPickHeroPanels, setAutoPickHeroPanels] = useState<boolean>(true);
  const [aspect, setAspect] = useState<'16:9' | '9:16'>('16:9');
  const [resolution, setResolution] = useState<'720p' | '1080p'>('720p');
  const [scope, setScope] = useState<ExportScopeMode>(totalPages > 3 ? 'preview3' : 'all');
  const [customStart, setCustomStart] = useState<number>(1);
  const [customEnd, setCustomEnd] = useState<number>(Math.min(3, totalPages));

  const [enableTts, setEnableTts] = useState<boolean>(true);
  const [enableSfx, setEnableSfx] = useState<boolean>(true);
  const [duckMusic, setDuckMusic] = useState<boolean>(true);
  const [burnSubtitles, setBurnSubtitles] = useState<boolean>(true);
  const [useGflowClips, setUseGflowClips] = useState<boolean>(true);
  const [bgmPresets, setBgmPresets] = useState<BgmPresetItem[]>(DEFAULT_BGM_PRESETS);
  const [sfxCues, setSfxCues] = useState<ComicSfxCueItem[]>(DEFAULT_COMIC_SFX_CATALOG);
  const [selectedBgmPreset, setSelectedBgmPreset] = useState<string | null>(null);
  const [recommendedBgmPreset, setRecommendedBgmPreset] = useState<string | null>(null);
  const [bgmPath, setBgmPath] = useState<string>('');
  const [bgmVolume, setBgmVolume] = useState<number>(0.25);

  // Collapsible Drawers (keep default closed so all 4 bottom publishing cards fit cleanly above the fold at 1280x800/720!)
  const [masteringDrawerOpen, setMasteringDrawerOpen] = useState<boolean>(false);
  const [voiceDrawerOpen, setVoiceDrawerOpen] = useState<boolean>(false);
  const [gflowDrawerOpen, setGflowDrawerOpen] = useState<boolean>(false);

  // Voice Casting State
  const [speakers, setSpeakers] = useState<AnimaticVoiceAssignment[]>([]);
  const [voiceCatalog, setVoiceCatalog] = useState<AnimaticVoiceCatalogItem[]>([]);
  const [voicesLoading, setVoicesLoading] = useState<boolean>(false);
  const [voicesSavedAt, setVoicesSavedAt] = useState<number>(0);

  // Cloud clips count & Full-Book Living Panels summary
  const [cloudClips, setCloudClips] = useState<AnimaticCloudClip[]>([]);
  const [livingPanelsMap, setLivingPanelsMap] = useState<Record<string, LivingPanelEntry>>({});
  const [autoHeroIds, setAutoHeroIds] = useState<string[]>([]);
  const [backendLivingCount, setBackendLivingCount] = useState<number | null>(null);
  const [backendSparsityPct, setBackendSparsityPct] = useState<number | null>(null);
  const [backendEstSec, setBackendEstSec] = useState<number | null>(null);
  const [autoAssignBusy, setAutoAssignBusy] = useState<boolean>(false);

  // Live Render Job State
  const [activeJob, setActiveJob] = useState<JobState | null>(null);
  const [renderBusy, setRenderBusy] = useState<boolean>(false);
  const [mp4Result, setMp4Result] = useState<AnimaticMp4JobResult | null>(null);
  const [renderError, setRenderError] = useState<string>('');
  const pollTimerRef = useRef<number | null>(null);

  const availableLangs = project.available_languages?.length ? project.available_languages : ['zh'];

  const stopPolling = useCallback(() => {
    if (pollTimerRef.current) {
      window.clearInterval(pollTimerRef.current);
      pollTimerRef.current = null;
    }
  }, []);

  useEffect(() => () => stopPolling(), [stopPolling]);

  // Reset scope defaults on project switch
  useEffect(() => {
    setScope(totalPages > 3 ? 'preview3' : 'all');
    setCustomStart(1);
    setCustomEnd(Math.min(3, totalPages));
    setRenderError('');
  }, [project.id, totalPages]);

  // Load cloud clips badge count & Full-Book Living Panels summary
  const loadLivingSummary = useCallback(async () => {
    try {
      const [clipsRes, livingRes] = await Promise.all([
        studioApi.listAnimaticClips(project.id).catch(() => ({ project_id: project.id, clips: [] })),
        studioApi.listLivingPanels(project.id).catch(() => null),
      ]);
      setCloudClips(clipsRes.clips || []);
      if (livingRes) {
        setLivingPanelsMap(livingRes.panels || {});
        setAutoHeroIds(livingRes.auto_hero_panels || []);
        if (typeof livingRes.configured_living_count === 'number') {
          setBackendLivingCount(livingRes.configured_living_count);
        }
        if (typeof livingRes.sparsity_pct === 'number') {
          setBackendSparsityPct(Math.round(livingRes.sparsity_pct));
        }
        if (typeof livingRes.estimated_render_sec === 'number') {
          setBackendEstSec(livingRes.estimated_render_sec);
        }
      }
    } catch {
      // non-fatal
    }
  }, [project.id]);

  useEffect(() => {
    void loadLivingSummary();
  }, [loadLivingSummary]);

  // Load Built-in Procedural BGM + Comic SFX Catalogs & Project Telemetry Auto-Recommendation
  useEffect(() => {
    let cancelled = false;
    void Promise.all([
      studioApi.getBgmCatalog().catch(() => null),
      studioApi.getSfxCatalog().catch(() => null),
      studioApi.getProjectTelemetry(project.id).catch(() => null),
    ]).then(([bgmRes, sfxRes, telRes]) => {
      if (cancelled) return;
      if (bgmRes?.presets && bgmRes.presets.length > 0) {
        setBgmPresets(bgmRes.presets);
      }
      const rawSfx = sfxRes?.cues || sfxRes?.presets || sfxRes?.sfx || [];
      if (rawSfx.length > 0) {
        const fallbackById = new Map(DEFAULT_COMIC_SFX_CATALOG.map((c) => [c.id, c]));
        setSfxCues(
          rawSfx.map((item) => {
            const fallback = fallbackById.get(item.id);
            const derivedTrigger =
              item.trigger_hint ||
              fallback?.trigger_hint ||
              (Array.isArray(item.triggers)
                ? item.triggers[0]
                : typeof item.triggers === 'string'
                  ? item.triggers
                      .split('|')
                      .map((s) => s.replace(/[\\^$.*+?()[\]{}…]/g, '').trim())
                      .find(Boolean)
                  : undefined);
            return {
              id: item.id,
              name: item.name || item.label || fallback?.name || item.id,
              category: item.category,
              duration_sec: item.duration_sec ?? fallback?.duration_sec,
              preview_url: item.preview_url,
              trigger_hint: derivedTrigger,
              description: item.description,
            };
          }),
        );
      }
      if (telRes?.recommended_bgm_preset) {
        setRecommendedBgmPreset(telRes.recommended_bgm_preset);
      }
    });
    return () => {
      cancelled = true;
    };
  }, [project.id]);

  const configuredLivingCount = useMemo(() => {
    const derived = Object.values(livingPanelsMap).filter((p) => p.mode !== 'static').length;
    return backendLivingCount !== null ? Math.max(derived, backendLivingCount) : derived;
  }, [backendLivingCount, livingPanelsMap]);

  const totalPanelsCount = useMemo(() => {
    const mapTotal = Object.keys(livingPanelsMap).length;
    if (mapTotal > 0) return mapTotal;
    return Math.max(1, totalPages * 4);
  }, [livingPanelsMap, totalPages]);

  const effectiveActiveCount =
    configuredLivingCount > 0 ? configuredLivingCount : autoHeroIds.length || Math.max(1, Math.round(totalPages * 0.8));
  const sparsityPct =
    backendSparsityPct !== null && configuredLivingCount > 0
      ? Math.min(100, Math.max(0, backendSparsityPct))
      : Math.min(100, Math.round((effectiveActiveCount / totalPanelsCount) * 100));

  const handleAutoAssignFullBookLiving = async () => {
    setAutoAssignBusy(true);
    try {
      const res = await studioApi.autoPopulateLivingPanels(project.id, {
        overwrite: false,
        max_per_page: 1,
        target_ratio: 0.18,
      });
      if (res.panels) setLivingPanelsMap(res.panels);
      if (res.auto_hero_panels) setAutoHeroIds(res.auto_hero_panels);
      if (typeof res.configured_living_count === 'number') {
        setBackendLivingCount(res.configured_living_count);
      }
      if (typeof res.sparsity_pct === 'number') {
        setBackendSparsityPct(Math.round(res.sparsity_pct));
      }
      if (typeof res.estimated_render_sec === 'number') {
        setBackendEstSec(res.estimated_render_sec);
      }
      const totalLiving =
        typeof res.configured_living_count === 'number'
          ? res.configured_living_count
          : Object.values(res.panels || {}).filter((p) => p.mode !== 'static').length;
      onToast(
        `已按黄金稀疏法则（~18%）精选 ${totalLiving} 个 2.5D 高光动态格（真景深零抖动，阅读与 MP4 即时生效）！`,
        'success',
      );
    } catch (e) {
      onToast(`智能精选高光动态格失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
    } finally {
      setAutoAssignBusy(false);
    }
  };

  // Load voice casting when drawer opens or language changes
  const loadVoices = useCallback(async () => {
    setVoicesLoading(true);
    try {
      const res = await studioApi.getAnimaticVoices(project.id, exportLang);
      const cat =
        res.voice_catalog && res.voice_catalog.length > 0
          ? res.voice_catalog
          : res.catalog && res.catalog.length > 0
            ? res.catalog
            : res.available_voices && res.available_voices.length > 0
              ? res.available_voices
              : FALLBACK_VOICE_CATALOG[exportLang] || FALLBACK_VOICE_CATALOG.zh;
      setVoiceCatalog(cat);

      if (Array.isArray(res.speakers) && res.speakers.length > 0) {
        setSpeakers(
          res.speakers.map((s) => ({
            speaker: s.speaker,
            voice: s.voice || cat[0]?.id || 'zh-CN-YunjianNeural',
            rate: s.rate || '+0%',
            pitch: s.pitch || '+0Hz',
            count: s.beat_count ?? s.count,
            sample_text: s.sample_line ?? s.sample_text,
          })),
        );
      } else {
        const dict = res.voices || res.voice_cast || {};
        const entries = Object.entries(dict).map(([spk, val]) => {
          const obj = typeof val === 'string' ? { voice: val } : val;
          return {
            speaker: spk,
            voice: obj.voice || cat[0]?.id || 'zh-CN-YunjianNeural',
            rate: obj.rate || '+0%',
            pitch: obj.pitch || '+0Hz',
          };
        });
        setSpeakers(
          entries.length > 0
            ? entries
            : [{ speaker: '旁白', voice: cat[0]?.id || 'zh-CN-YunjianNeural', rate: '+0%' }],
        );
      }
    } catch {
      const fallbackCat = FALLBACK_VOICE_CATALOG[exportLang] || FALLBACK_VOICE_CATALOG.zh;
      setVoiceCatalog(fallbackCat);
      setSpeakers((prev) =>
        prev.length > 0
          ? prev
          : [{ speaker: '旁白', voice: fallbackCat[0].id, rate: '+0%' }],
      );
    } finally {
      setVoicesLoading(false);
    }
  }, [exportLang, project.id]);

  useEffect(() => {
    if (!voiceDrawerOpen) return;
    void loadVoices();
  }, [voiceDrawerOpen, loadVoices]);

  const handleVoiceFieldChange = async (
    speakerName: string,
    patch: Partial<Pick<AnimaticVoiceAssignment, 'voice' | 'rate'>>,
  ) => {
    const next = speakers.map((s) => (s.speaker === speakerName ? { ...s, ...patch } : s));
    setSpeakers(next);
    const payloadMap: Record<string, { voice: string; rate?: string; pitch?: string }> = {};
    for (const s of next) {
      payloadMap[s.speaker] = { voice: s.voice, rate: s.rate || '+0%', pitch: s.pitch || '+0Hz' };
    }
    try {
      await studioApi.setAnimaticVoices(project.id, {
        lang: exportLang,
        language: exportLang,
        voices: payloadMap,
      });
      setVoicesSavedAt(Date.now());
    } catch (e) {
      onToast(`保存声线设定失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
    }
  };

  const pageRange = useMemo(() => {
    if (scope === 'preview3') return { start: 1, end: Math.min(3, totalPages) };
    if (scope === 'current') {
      const pg = Math.max(1, Math.min(totalPages, currentPage || 1));
      return { start: pg, end: pg };
    }
    if (scope === 'all') return { start: 1, end: totalPages };
    const s = Math.max(1, Math.min(totalPages, customStart || 1));
    const e = Math.max(s, Math.min(totalPages, customEnd || s));
    return { start: s, end: e };
  }, [currentPage, customEnd, customStart, scope, totalPages]);

  const handlePickBgm = async () => {
    if (!hasDesktopBridge()) {
      onToast('浏览器模式请直接粘贴本地音频路径（.mp3 / .wav）', 'info');
      return;
    }
    const picked = await pickBgmFileNative();
    if (picked) setBgmPath(picked);
  };

  const startPollingJob = (jobId: string) => {
    stopPolling();
    const tick = async () => {
      try {
        const job = await studioApi.getJob(jobId);
        setActiveJob(job);
        if (job.status === 'completed' || job.status === 'done') {
          stopPolling();
          setRenderBusy(false);
          const parsed = extractMp4Result(job);
          if (parsed) setMp4Result(parsed);
          playSuccessAura();
          onToast('动态漫画视频 (.MP4) + AI 配音渲染完成！', 'success');
        } else if (job.status === 'failed' || job.status === 'error' || job.status === 'cancelled') {
          stopPolling();
          setRenderBusy(false);
          const msg = job.error || '视频渲染任务失败';
          setRenderError(msg);
          onToast(`MP4 渲染失败: ${msg}`, 'error');
        }
      } catch {
        // tolerate transient poll jitter
      }
    };
    void tick();
    pollTimerRef.current = window.setInterval(() => void tick(), 900);
  };

  const handleExportMp4 = async () => {
    setRenderBusy(true);
    setRenderError('');
    try {
      if (!await confirmLanguageUse(project.id, exportLang, '导出')) return;
      setActiveJob(null);
      const res = await studioApi.exportAnimaticMp4(project.id, {
        render_mode: renderMode,
        auto_pick_hero_panels: autoPickHeroPanels,
        aspect,
        resolution,
        fps: 24,
        page_start: pageRange.start,
        page_end: pageRange.end,
        lang: exportLang,
        language: exportLang,
        enable_tts: enableTts,
        tts_provider: 'edge',
        enable_sfx: enableSfx,
        burn_subtitles: burnSubtitles,
        use_gflow_clips: useGflowClips,
        bgm_preset: selectedBgmPreset || undefined,
        bgm_path: bgmPath.trim() || undefined,
        bgm_volume: bgmVolume,
        duck_music: duckMusic,
      });

      if (res.mp4_url) {
        setMp4Result({
          mp4_url: res.mp4_url,
          mp4_path: res.mp4_path,
          srt_url: res.srt_url,
          srt_path: res.srt_path,
          aspect,
          lang: exportLang,
        });
        setRenderBusy(false);
        playSuccessAura();
        onToast('动态漫画视频 (.MP4) 导出完成！', 'success');
        return;
      }

      const jobId = res.job_id || res.job?.id || res.id;
      if (jobId) {
        if (res.job) setActiveJob(res.job);
        startPollingJob(jobId);
      } else {
        setRenderBusy(false);
        onToast('已提交动态漫画渲染任务', 'info');
      }
    } catch (e) {
      const msg = e instanceof Error ? e.message : String(e);
      setRenderError(msg);
      setRenderBusy(false);
      onToast(`启动 MP4 导出失败: ${msg}`, 'error');
    }
  };

  const progressStageMeta = useMemo(() => {
    if (!activeJob) return null;
    const rawStage = String(activeJob.stage || '').toLowerCase();
    const rawProg =
      typeof activeJob.progress === 'number'
        ? activeJob.progress <= 1
          ? activeJob.progress * 100
          : activeJob.progress
        : activeJob.overall_pct || 0;
    const pct = Math.max(0, Math.min(100, Math.round(rawProg)));
    const stageIdx = rawStage.includes('assemble') || rawStage.includes('mux')
      ? 3
      : rawStage.includes('render') || rawStage.includes('video') || rawStage.includes('beat')
        ? 2
        : 1;
    const label =
      activeJob.stage_label ||
      (stageIdx === 1
        ? '1/3 合成角色配音 (Edge TTS · 0显存)'
        : stageIdx === 2
          ? '2/3 渲染动态分格 (零显存运镜 + 字幕)'
          : '3/3 封装动态漫画视频 (.MP4 + .SRT)');
    return {
      pct,
      stageIdx,
      label,
      currentBeat: activeJob.current_beat,
      totalBeats: activeJob.total_beats,
      etaSec: typeof activeJob.eta_sec === 'number' ? Math.max(0, Math.round(activeJob.eta_sec)) : null,
    };
  }, [activeJob]);

  return (
    <section
      data-testid="export-card-animatic-mp4"
      data-glow-card=""
      className="rounded-2xl bg-gradient-to-br from-indigo-500/[0.08] via-studio-surface/90 to-rose-500/[0.08] border border-studio-borderStrong p-3.5 space-y-2.5 shadow-sm"
    >
      {/* Top Flagship Header */}
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2.5">
        <div className="flex items-center gap-2.5 flex-1 min-w-0">
          <div className="w-9 h-9 rounded-xl bg-gradient-to-br from-rose-500 via-indigo-600 to-violet-600 flex items-center justify-center text-white shadow-md shrink-0">
            <Clapperboard className="w-4.5 h-4.5" />
          </div>
          <div className="min-w-0">
            <div className="flex items-center gap-1.5 flex-wrap">
              <h3 className="text-[13.5px] font-bold text-studio-text">
                导出动态漫画视频 + AI 配音 (.MP4)
              </h3>
              <span className="px-2 py-0.5 rounded-full studio-badge-rose text-[10px] font-bold">
                MP4 + SRT
              </span>
              <span className="px-2 py-0.5 rounded-full studio-badge-emerald text-[10px] font-semibold">
                零本地显存 · 原位动态格
              </span>
            </div>
            <p className="text-[11px] text-studio-secondary truncate mt-0.5">
              真 2.5D 前背景分层视差 + 破格而出 + 拟声音效卡点 + 分角色 AI 配音（推荐仅活化 15–22% 高光格形成反差！）
            </p>
          </div>
        </div>

        <button
          type="button"
          data-testid="export-run-animatic-mp4-btn"
          disabled={renderBusy || project.pages.length === 0}
          onClick={() => void handleExportMp4()}
          className="h-9 px-4 rounded-xl bg-gradient-to-r from-rose-600 via-indigo-600 to-violet-600 hover:from-rose-500 hover:via-indigo-500 hover:to-violet-500 text-white text-xs font-bold flex items-center gap-2 disabled:opacity-50 shrink-0 spatial-cta-energy"
        >
          {renderBusy ? (
            <Loader2 className="w-4 h-4 animate-spin" />
          ) : (
            <Film className="w-4 h-4" />
          )}
          <span>
            {renderBusy
              ? '正在零显存渲染 MP4…'
              : `一键导出动态漫画 MP4 (P${pageRange.start}${pageRange.end > pageRange.start ? `–P${pageRange.end}` : ''})`}
          </span>
        </button>
      </div>

      {/* Unified Compact Render Mode (LiquidTabs) + Full-Book Living Telemetry Ribbon */}
      <div
        data-testid="mp4-living-summary-bar"
        className="pt-2 border-t border-studio-border/70 flex items-center justify-between gap-2 flex-wrap text-[11px]"
      >
        <div className="flex items-center gap-2 flex-wrap">
          <LiquidTabs<'living_manga' | 'panel_cinematic'>
            value={renderMode}
            onChange={setRenderMode}
            className="bg-studio-panel/85"
            buttonClassName="h-6 px-2.5 text-[11px] font-semibold"
            options={[
              {
                id: 'living_manga',
                testId: 'mp4-mode-living_manga',
                icon: <Sparkles className="w-3 h-3" />,
                label: '整页动态漫画',
                pillClassName: 'bg-gradient-to-r from-indigo-600 to-violet-600 shadow-sm',
              },
              {
                id: 'panel_cinematic',
                testId: 'mp4-mode-panel_cinematic',
                icon: <Film className="w-3 h-3" />,
                label: '逐格演播模式',
              },
            ]}
          />

          <label className="flex items-center gap-1 cursor-pointer text-[11px] text-studio-secondary hover:text-studio-text shrink-0">
            <input
              type="checkbox"
              data-testid="mp4-toggle-auto-hero"
              checked={autoPickHeroPanels}
              onChange={(e) => setAutoPickHeroPanels(e.target.checked)}
              className="accent-indigo-500 rounded"
            />
            <span>智能动态主格</span>
          </label>

          <span
            data-testid="mp4-living-count-badge"
            title="黄金稀疏法则：推荐仅活化 15–22% 高光格，让静态原画与 2.5D 动态高光形成惊艳反差"
            className={`px-2 py-0.5 rounded-full font-semibold ${
              sparsityPct > 35
                ? 'studio-badge-amber'
                : configuredLivingCount > 0
                  ? 'studio-badge-emerald'
                  : 'studio-badge-indigo'
            }`}
          >
            {configuredLivingCount > 0
              ? `✨ ${configuredLivingCount} 高光格 / ${totalPages}页 (${sparsityPct}%${sparsityPct <= 28 ? ' · 黄金反差' : ' · 建议精简'})`
              : `推荐 ${autoHeroIds.length || totalPages} 高光格 / ${totalPages}页 (~${sparsityPct}%)`}
          </span>
          <span className="hidden xl:inline text-studio-muted font-mono tabular-nums text-[10.5px]">
            预计{' '}
            {(() => {
              const span = Math.max(1, pageRange.end - pageRange.start + 1);
              const totalSec =
                backendEstSec && totalPages > 0
                  ? Math.max(4, Math.round((backendEstSec * span) / totalPages))
                  : span * (resolution === '1080p' ? 14 : 9);
              return totalSec >= 60
                ? `${Math.floor(totalSec / 60)}分${totalSec % 60 > 0 ? `${totalSec % 60}秒` : ''}`
                : `${totalSec}秒`;
            })()}
          </span>
        </div>

        <button
          type="button"
          data-testid="mp4-auto-assign-living-btn"
          disabled={autoAssignBusy || project.pages.length === 0}
          onClick={() => void handleAutoAssignFullBookLiving()}
          className="h-7 px-2.5 rounded-lg studio-soft-indigo-btn text-[11px] font-semibold flex items-center gap-1 disabled:opacity-50 shrink-0 active:scale-[0.97]"
        >
          {autoAssignBusy ? (
            <Loader2 className="w-3 h-3 animate-spin" />
          ) : (
            <Sparkles className="w-3 h-3" />
          )}
          <span>{autoAssignBusy ? '精选中…' : '✨ 智能精选高光动态格'}</span>
        </button>
      </div>

      {/* Novice 1-Click Controls Row */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2.5 text-[11px]">
        {/* Aspect Ratio */}
        <div className="space-y-1">
          <span className="text-studio-muted font-medium block">画幅比例</span>
          <LiquidTabs<'16:9' | '9:16'>
            value={aspect}
            onChange={setAspect}
            fullWidth
            className="bg-studio-panel"
            buttonClassName="h-7 text-[11px] font-semibold"
            options={[
              { id: '16:9', testId: 'mp4-aspect-16x9', label: '16:9 横屏', pillClassName: 'bg-indigo-600 shadow-sm' },
              { id: '9:16', testId: 'mp4-aspect-9x16', label: '9:16 竖屏', pillClassName: 'bg-rose-600 shadow-sm' },
            ]}
          />
        </div>

        {/* Resolution */}
        <div className="space-y-1">
          <span className="text-studio-muted font-medium block">输出清晰度</span>
          <LiquidTabs<'720p' | '1080p'>
            value={resolution}
            onChange={setResolution}
            fullWidth
            className="bg-studio-panel"
            buttonClassName="h-7 text-[11px] font-semibold"
            options={[
              { id: '720p', testId: 'mp4-res-720p', label: '720p 快速', pillClassName: 'bg-indigo-600 shadow-sm' },
              { id: '1080p', testId: 'mp4-res-1080p', label: '1080p 超清', pillClassName: 'bg-indigo-600 shadow-sm' },
            ]}
          />
        </div>

        {/* Page Scope */}
        <label className="space-y-1">
          <span className="text-studio-muted font-medium block">导出页码范围</span>
          <div className="flex items-center gap-1">
            <select
              data-testid="mp4-scope-select"
              value={scope}
              onChange={(e) => setScope(e.target.value as ExportScopeMode)}
              className="studio-select flex-1 h-8 px-2 text-xs"
            >
              {totalPages > 1 && (
                <option value="preview3">试看前 {Math.min(3, totalPages)} 页 (快速导出)</option>
              )}
              <option value="current">仅当前页 (P{currentPage || 1})</option>
              <option value="all">全本 {totalPages} 页动态漫画</option>
              <option value="custom">自定义页码区间…</option>
            </select>
            {scope === 'custom' && (
              <div className="flex items-center gap-1 shrink-0">
                <input
                  type="number"
                  min={1}
                  max={totalPages}
                  value={customStart}
                  onChange={(e) => setCustomStart(Number(e.target.value) || 1)}
                  className="studio-input w-12 h-8 px-1.5 text-xs font-mono text-center"
                />
                <span className="text-studio-muted">-</span>
                <input
                  type="number"
                  min={customStart}
                  max={totalPages}
                  value={customEnd}
                  onChange={(e) => setCustomEnd(Number(e.target.value) || totalPages)}
                  className="studio-input w-12 h-8 px-1.5 text-xs font-mono text-center"
                />
              </div>
            )}
          </div>
        </label>

        {/* Language Audio Track */}
        <label className="space-y-1">
          <span className="text-studio-muted font-medium block">语言声道 (同步台词与配音)</span>
          <select
            data-testid="mp4-lang-select"
            value={exportLang}
            onChange={(e) => onChangeExportLang(e.target.value)}
            className="studio-select w-full h-8 px-2 text-xs"
          >
            {LANG_META_FALLBACK.map((m) => (
              <option key={m.code} value={m.code}>
                {m.native} ({m.code}){availableLangs.includes(m.code) ? ' · 已有译轨' : ''}
              </option>
            ))}
          </select>
        </label>
      </div>

      {/* Collapsible Sub-Drawers Row: Procedural BGM & Mastering + Voice Casting + Single-Shot gflow Cloud Upgrade */}
      <div className="pt-1.5 border-t border-studio-border/60 flex items-center gap-2 flex-wrap">
        <button
          type="button"
          data-testid="mp4-mastering-drawer-toggle"
          onClick={() => setMasteringDrawerOpen((v) => !v)}
          className={`h-7.5 py-1 px-2.5 rounded-lg border text-[11.5px] font-semibold flex items-center gap-1.5 transition active:scale-[0.97] ${
            masteringDrawerOpen
              ? 'studio-badge-indigo'
              : 'bg-studio-panel/80 hover:bg-studio-hover border-studio-border text-studio-text'
          }`}
        >
          <Music className="w-3.5 h-3.5 studio-accent-text" />
          <span>
            配音与配乐设置
            {selectedBgmPreset
              ? ` · ${bgmPresets.find((p) => p.id === selectedBgmPreset)?.name || selectedBgmPreset}`
              : ' (已智能预设)'}
          </span>
          {masteringDrawerOpen ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
        </button>

        <button
          type="button"
          data-testid="animatic-voice-casting-toggle"
          onClick={() => setVoiceDrawerOpen((v) => !v)}
          className={`h-7.5 py-1 px-2.5 rounded-lg border text-[11.5px] font-semibold flex items-center gap-1.5 transition active:scale-[0.97] ${
            voiceDrawerOpen
              ? 'studio-badge-indigo'
              : 'bg-studio-panel/80 hover:bg-studio-hover border-studio-border text-studio-text'
          }`}
        >
          <Mic className="w-3.5 h-3.5 studio-accent-text" />
          <span>角色声线配音表</span>
          {voiceDrawerOpen ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
        </button>

        <button
          type="button"
          data-testid="export-gflow-drawer-toggle"
          onClick={() => setGflowDrawerOpen((v) => !v)}
          className={`h-7.5 py-1 px-2.5 rounded-lg border text-[11.5px] font-semibold flex items-center gap-1.5 transition active:scale-[0.97] ${
            gflowDrawerOpen
              ? 'studio-badge-emerald'
              : 'bg-studio-panel/80 hover:bg-studio-hover border-studio-border text-studio-text'
          }`}
        >
          <Cloud className="w-3.5 h-3.5 studio-emerald-text" />
          <span>
            云端 AI 动态格
            {cloudClips.length > 0 ? ` · ${cloudClips.length}` : ''}
          </span>
          {gflowDrawerOpen ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
        </button>
      </div>

      {/* Expandable 2100 Procedural BGM Wave Orb + Mastering Switches */}
      {masteringDrawerOpen && (
        <div
          data-testid="mp4-mastering-drawer"
          className="rounded-xl border border-studio-border bg-studio-panel/85 p-3 space-y-2.5"
        >
          <BgmWaveOrb
            presets={bgmPresets}
            selectedPresetId={selectedBgmPreset}
            recommendedPresetId={recommendedBgmPreset}
            onSelectPreset={(id) => setSelectedBgmPreset(id)}
            previewBaseUrl="/api/workbench/bgm/preview"
            compact
          />

          <SfxSoundboardCard
            cues={sfxCues}
            enabled={enableSfx}
            onToggleEnabled={setEnableSfx}
            previewBaseUrl="/api/workbench/sfx/preview"
            compact
          />

          <div className="pt-2 border-t border-studio-border/60 flex items-center gap-x-4 gap-y-1.5 flex-wrap text-[11.5px]">
            <label className="flex items-center gap-1.5 cursor-pointer text-studio-text">
              <input
                type="checkbox"
                data-testid="mp4-toggle-tts"
                checked={enableTts}
                onChange={(e) => setEnableTts(e.target.checked)}
                className="accent-indigo-500 rounded"
              />
              <span>AI 角色配音（免费·零显存）</span>
            </label>
            <label
              className="flex items-center gap-1.5 cursor-pointer text-studio-text"
              title="按漫画拟声词（轰/咔哒/滋啦/呼）与一击演出自动卡点合成 8 种程序化音效"
            >
              <input
                type="checkbox"
                data-testid="mp4-toggle-sfx"
                checked={enableSfx}
                onChange={(e) => setEnableSfx(e.target.checked)}
                className="accent-indigo-500 rounded"
              />
              <span>漫画拟声音效 (SFX)</span>
            </label>
            <label className="flex items-center gap-1.5 cursor-pointer text-studio-text">
              <input
                type="checkbox"
                data-testid="mp4-toggle-ducking"
                checked={duckMusic}
                onChange={(e) => setDuckMusic(e.target.checked)}
                className="accent-indigo-500 rounded"
              />
              <span>人声智能压低配乐</span>
            </label>
            <label className="flex items-center gap-1.5 cursor-pointer text-studio-text">
              <input
                type="checkbox"
                data-testid="mp4-toggle-subtitles"
                checked={burnSubtitles}
                onChange={(e) => setBurnSubtitles(e.target.checked)}
                className="accent-indigo-500 rounded"
              />
              <span>烧录动态漫画双行字幕</span>
            </label>
            <label className="flex items-center gap-1.5 cursor-pointer text-studio-text">
              <input
                type="checkbox"
                data-testid="mp4-toggle-gflow-clips"
                checked={useGflowClips}
                onChange={(e) => setUseGflowClips(e.target.checked)}
                className="accent-indigo-500 rounded"
              />
              <span>
                融合云端 AI 动态镜头
                {cloudClips.length > 0 ? ` (${cloudClips.length} 镜)` : ''}
              </span>
            </label>
          </div>

          {/* Optional Local Custom BGM Path + Native Picker + Volume Slider */}
          <div className="flex items-center gap-2 flex-wrap pt-1.5 border-t border-studio-border/60 text-[11px]">
            <span className="text-studio-muted shrink-0">自定义本地配乐 (可选)</span>
            <input
              type="text"
              data-testid="mp4-bgm-path-input"
              value={bgmPath}
              onChange={(e) => setBgmPath(e.target.value)}
              placeholder="留空则使用上方精选配乐，或选择本地 .mp3 / .wav…"
              className="studio-input flex-1 min-w-[160px] h-7 px-2 text-[11px]"
            />
            <button
              type="button"
              data-testid="mp4-pick-bgm-btn"
              onClick={() => void handlePickBgm()}
              className="h-7 px-2.5 rounded-md bg-studio-surface hover:bg-studio-hover border border-studio-border text-studio-text font-medium flex items-center gap-1 shrink-0"
            >
              <FolderOpen className="w-3 h-3" />
              <span>本地音频</span>
            </button>
            <div className="flex items-center gap-1.5 shrink-0">
              <Volume2 className="w-3.5 h-3.5 text-studio-muted" />
              <input
                type="range"
                data-testid="mp4-bgm-volume-slider"
                min={0}
                max={1}
                step={0.05}
                value={bgmVolume}
                onChange={(e) => setBgmVolume(Number(e.target.value))}
                className="studio-range w-20"
              />
              <span className="font-mono tabular-nums text-[10.5px] text-studio-muted w-8 text-right">
                {Math.round(bgmVolume * 100)}%
              </span>
            </div>
          </div>
        </div>
      )}

      {/* Voice Casting Drawer */}
      {voiceDrawerOpen && (
        <div
          data-testid="animatic-voice-casting-drawer"
          className="rounded-xl border border-studio-border bg-studio-panel p-3 space-y-2.5"
        >
          <div className="flex items-center justify-between gap-2">
            <div className="text-xs font-semibold text-studio-text flex items-center gap-1.5">
              <Mic className="w-3.5 h-3.5 studio-accent-text" />
              <span>分角色神经网络配音表（{exportLang.toUpperCase()} · 修改即自动保存）</span>
            </div>
            {voicesSavedAt > 0 && (
              <span
                data-testid="voice-cast-saved-badge"
                className="text-[10.5px] studio-badge-emerald px-2 py-0.5 rounded-full font-semibold flex items-center gap-1"
              >
                <Check className="w-3 h-3" /> 已自动保存
              </span>
            )}
          </div>

          {voicesLoading ? (
            <div className="py-4 flex items-center justify-center gap-2 text-xs text-studio-muted">
              <Loader2 className="w-3.5 h-3.5 animate-spin studio-accent-text" />
              <span>正在分析全书角色对白并匹配神经网络声线…</span>
            </div>
          ) : (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-2">
              {speakers.map((spk) => (
                <div
                  key={spk.speaker}
                  data-testid={`voice-row-${spk.speaker}`}
                  className="rounded-lg bg-studio-surface border border-studio-border p-2 flex items-center gap-2"
                >
                  <div className="min-w-[74px] max-w-[96px]">
                    <div className="text-xs font-semibold text-studio-text truncate" title={spk.speaker}>
                      {spk.speaker}
                    </div>
                    {typeof spk.count === 'number' && (
                      <div className="text-[10px] text-studio-muted font-mono">{spk.count} 句台词</div>
                    )}
                  </div>
                  <select
                    data-testid={`voice-select-${spk.speaker}`}
                    value={spk.voice}
                    onChange={(e) => void handleVoiceFieldChange(spk.speaker, { voice: e.target.value })}
                    className="studio-select flex-1 min-w-0 h-7 px-1.5 text-[11px]"
                  >
                    {(voiceCatalog.length > 0 ? voiceCatalog : FALLBACK_VOICE_CATALOG.zh).map((v) => (
                      <option key={v.id} value={v.id}>
                        {v.label || v.name || v.id}
                      </option>
                    ))}
                  </select>
                  <select
                    data-testid={`voice-rate-${spk.speaker}`}
                    value={spk.rate || '+0%'}
                    onChange={(e) => void handleVoiceFieldChange(spk.speaker, { rate: e.target.value })}
                    className="studio-select w-[86px] h-7 px-1 text-[10.5px] font-mono shrink-0"
                  >
                    {RATE_OPTIONS.map((r) => (
                      <option key={r.value} value={r.value}>
                        {r.label}
                      </option>
                    ))}
                  </select>
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {/* Single-Shot gflow Cloud AI Video Upgrade Drawer */}
      {gflowDrawerOpen && (
        <GflowBeatUpgradePanel
          project={project}
          initialPage={currentPage || 1}
          defaultAspect={aspect}
          onClipsChanged={setCloudClips}
          onToast={onToast}
        />
      )}

      {/* Live 3-Stage Render Progress Bar with Holographic Scan Beam */}
      {renderBusy && (
        <div
          data-testid="animatic-mp4-progress-box"
          className="relative overflow-hidden rounded-xl bg-studio-panel border border-studio-borderStrong p-3 space-y-2"
        >
          <div aria-hidden="true" className="spatial-holo-scan" />
          <div className="flex items-center justify-between text-xs gap-2">
            <span className="font-semibold text-studio-text flex items-center gap-2">
              <Loader2 className="w-3.5 h-3.5 animate-spin studio-accent-text shrink-0" />
              <span>{progressStageMeta?.label || '正在准备零显存动态漫画渲染管线…'}</span>
            </span>
            <span className="font-mono font-bold studio-accent-text shrink-0">
              {progressStageMeta?.totalBeats
                ? `镜 ${progressStageMeta.currentBeat || 0}/${progressStageMeta.totalBeats} · `
                : ''}
              {progressStageMeta?.etaSec !== null && progressStageMeta?.etaSec !== undefined && progressStageMeta.etaSec > 0
                ? `预计剩余 ${progressStageMeta.etaSec}s · `
                : ''}
              {progressStageMeta?.pct ?? 5}%
            </span>
          </div>
          <div className="h-2 rounded-full bg-studio-surface overflow-hidden">
            <div
              className="h-full bg-gradient-to-r from-rose-500 via-indigo-500 to-emerald-500 transition-all duration-300"
              style={{ width: `${Math.max(4, progressStageMeta?.pct ?? 6)}%` }}
            />
          </div>
          <div className="grid grid-cols-3 gap-1.5 text-[10.5px]">
            {[
              { idx: 1, label: '1/3 合成角色配音' },
              { idx: 2, label: '2/3 渲染动态分格' },
              { idx: 3, label: '3/3 封装动态漫画视频' },
            ].map((st) => {
              const cur = progressStageMeta?.stageIdx ?? 1;
              const active = cur === st.idx;
              const done = cur > st.idx;
              return (
                <div
                  key={st.idx}
                  className={`px-2 py-1 rounded-md border text-center font-medium ${
                    done
                      ? 'studio-badge-emerald'
                      : active
                        ? 'studio-badge-indigo font-semibold'
                        : 'bg-studio-surface border-studio-border text-studio-muted'
                  }`}
                >
                  {done ? '✓ ' : ''}
                  {st.label}
                </div>
              );
            })}
          </div>
        </div>
      )}

      {renderError && (
        <div
          data-testid="animatic-mp4-error-banner"
          className="rounded-lg studio-error-banner px-3 py-2 text-xs"
        >
          MP4 导出失败：{renderError}
        </div>
      )}

      {/* Completed 2100 Collector's Edition Export Reveal + Inline Video Player */}
      {mp4Result?.mp4_url && (
        <div data-testid="animatic-mp4-result-box" className="space-y-2.5">
          <SpatialExportReveal
            open
            variant="banner"
            title={project.title}
            subtitle="动态漫画视频已导出"
            coverUrl={project.pages[0]?.composed_url || project.pages[0]?.preview_url || null}
            formatLabel={`MP4 · ${aspect} · ${resolution}`}
            fileSizeBytes={mp4Result.file_size_bytes}
            durationSec={mp4Result.duration_sec}
            pageCount={pageRange.end - pageRange.start + 1}
            livingCount={configuredLivingCount || autoHeroIds.length}
            downloadUrl={mp4Result.mp4_url}
            onOpenInExplorer={
              mp4Result.mp4_path
                ? () => {
                    void openInExplorerNative(mp4Result.mp4_path!).then((r) => {
                      if (!r.ok) onToast(r.error || '请使用「下载」保存文件', 'info');
                    });
                  }
                : undefined
            }
            autoPlaySound={false}
          />
          <div className="rounded-xl bg-studio-panel border border-studio-borderStrong overflow-hidden">
            <div className="px-3.5 py-2 border-b border-studio-border flex items-center justify-between gap-2 flex-wrap">
              <span className="text-xs font-semibold text-studio-text flex items-center gap-1.5">
                <Sparkles className="w-3.5 h-3.5 studio-emerald-text" />
                <span>在线视频预览</span>
              </span>
              <div className="flex items-center gap-1.5 flex-wrap">
                <a
                  data-testid="animatic-mp4-download-link"
                  href={mp4Result.mp4_url}
                  download
                  className="h-7 px-2.5 rounded-lg bg-emerald-700 hover:bg-emerald-600 text-white text-[11px] font-semibold flex items-center gap-1"
                >
                  <Download className="w-3 h-3" />
                  <span>下载 MP4</span>
                </a>
                {mp4Result.srt_url && (
                  <a
                    data-testid="animatic-srt-download-link"
                    href={mp4Result.srt_url}
                    download
                    className="h-7 px-2.5 rounded-lg studio-badge-indigo text-[11px] font-semibold flex items-center gap-1 hover:opacity-90"
                  >
                    <FileText className="w-3 h-3" />
                    <span>下载 .SRT 字幕</span>
                  </a>
                )}
                {mp4Result.mp4_path && (
                  <button
                    type="button"
                    data-testid="animatic-open-explorer-btn"
                    onClick={async () => {
                      const res = await openInExplorerNative(mp4Result.mp4_path!);
                      if (!res.ok) onToast(res.error || '请使用「下载 MP4」保存文件', 'info');
                    }}
                    className="h-7 px-2.5 rounded-lg bg-studio-surface hover:bg-studio-hover border border-studio-border text-studio-text text-[11px] font-medium flex items-center gap-1"
                  >
                    <FolderOpen className="w-3 h-3" />
                    <span>打开文件夹</span>
                  </button>
                )}
              </div>
            </div>
            <div className="bg-black flex justify-center">
              <video
                data-testid="animatic-mp4-video-player"
                src={mp4Result.mp4_url}
                controls
                playsInline
                className="w-full max-h-[280px] bg-black"
              />
            </div>
          </div>
        </div>
      )}
    </section>
  );
};
