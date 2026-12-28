import { isActiveGeneration, pageMapping } from '../utils/formatters';
import React, { useEffect, useRef, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  BookMarked,
  BookOpen,
  CheckCircle2,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Command,
  Compass,
  Cpu,
  Download,
  FastForward,
  FolderOpen,
  FolderPlus,
  Gauge,
  GitBranch,
  Globe2,
  HelpCircle,
  Layers,
  Loader2,
  Moon,
  Radio,
  RefreshCw,
  Search,
  Settings2,
  Sliders,
  Sparkles,
  Stethoscope,
  Sun,
  Trash2,
  Volume2,
  VolumeX,
  XCircle,
} from 'lucide-react';
import { studioApi } from '../api/client';
import { LiquidTabs } from './LiquidTabs';
import { isSoundEnabled, onSoundEnabledChange, playGlassTick, setSoundEnabled } from './spatial2100';
import type {
  BackendCapabilities,
  DaemonInfo,
  JobState,
  ProjectDetail,
  ProjectSummary,
  StudioDoctorResponse,
  StudioMode,
  ThemeMode,
  VramStatusResponse,
  WorkspaceMode,
} from '../types/studio';

interface TopBarProps {
  daemon: DaemonInfo | null;
  isDesktop: boolean;
  backends: BackendCapabilities | null;
  wsConnected: boolean;
  projects: ProjectSummary[];
  activeProject: ProjectDetail | null;
  currentPage: number;
  workspaceMode: WorkspaceMode;
  studioMode: StudioMode;
  activeJob: JobState | null;
  theme: ThemeMode;
  onChangeWorkspaceMode: (mode: WorkspaceMode) => void;
  onChangeStudioMode: (mode: StudioMode) => void;
  onSelectProject: (projectId: string) => void;
  onSelectPage: (page: number) => void;
  onCreateProject: () => void;
  onOpenProjectSettings: () => void;
  onOpenCharacterTemplates: () => void;
  onOpenContinuePages: () => void;
  onOpenWizard: () => void;
  onOpenProgress: () => void;
  onOpenExportModal: () => void;
  onOpenReader?: () => void;
  onOpenLocalization?: () => void;
  onOpenAiBridge: () => void;
  onOpenCommandPalette?: () => void;
  onOpenShortcuts: () => void;
  onToggleTheme: () => void;
  onGoHome?: () => void;
  onRefreshBackends?: () => Promise<void> | void;
  onToast?: (msg: string, kind?: 'info' | 'success' | 'error') => void;
}

export const TopBar: React.FC<TopBarProps> = ({
  daemon,
  isDesktop,
  backends,
  wsConnected,
  projects,
  activeProject,
  currentPage,
  workspaceMode,
  studioMode,
  activeJob,
  theme,
  onChangeWorkspaceMode,
  onChangeStudioMode,
  onSelectProject,
  onSelectPage,
  onCreateProject,
  onOpenProjectSettings,
  onOpenCharacterTemplates,
  onOpenContinuePages,
  onOpenWizard,
  onOpenProgress,
  onOpenExportModal,
  onOpenReader,
  onOpenLocalization,
  onOpenAiBridge,
  onOpenCommandPalette,
  onOpenShortcuts,
  onToggleTheme,
  onGoHome,
  onRefreshBackends,
  onToast,
}) => {
  const [menuOpen, setMenuOpen] = useState(false);
  const [enginePopoverOpen, setEnginePopoverOpen] = useState(false);
  const [vramPopoverOpen, setVramPopoverOpen] = useState(false);
  const [vramStatus, setVramStatus] = useState<VramStatusResponse | null>(null);
  const [vramBusy, setVramBusy] = useState(false);
  const [vramPolicyBusy, setVramPolicyBusy] = useState(false);
  const [soundOn, setSoundOn] = useState<boolean>(() => isSoundEnabled());

  useEffect(() => onSoundEnabledChange(setSoundOn), []);
  const [checkingEngine, setCheckingEngine] = useState(false);
  const [doctorReport, setDoctorReport] = useState<StudioDoctorResponse | null>(null);
  const [doctorLoading, setDoctorLoading] = useState(false);
  const [doctorError, setDoctorError] = useState<string | null>(null);
  const [query, setQuery] = useState('');
  const menuRef = useRef<HTMLDivElement>(null);
  const engineRef = useRef<HTMLDivElement>(null);
  const vramRef = useRef<HTMLDivElement>(null);

  const fetchVram = async () => {
    try {
      const res = await studioApi.getVramStatus();
      setVramStatus(res);
    } catch {
      // keep silent fallback if endpoint is unavailable
    }
  };

  useEffect(() => {
    void fetchVram();
    const id = window.setInterval(() => {
      if (document.visibilityState === 'visible') {
        void fetchVram();
      }
    }, 15000);
    return () => window.clearInterval(id);
  }, []);

  useEffect(() => {
    if (vramPopoverOpen) void fetchVram();
  }, [vramPopoverOpen]);

  const handleReleaseVram = async () => {
    setVramBusy(true);
    try {
      const res = await studioApi.releaseVram();
      if (res.status) setVramStatus(res.status);
      else await fetchVram();
      const freedText =
        typeof res.freed_mib === 'number' && res.freed_mib > 0
          ? `已释放 ${res.freed_mib} MiB 显存（当前 ${res.after_mib} MiB）`
          : res.message || '已向 ComfyUI 发送显存清理指令';
      onToast?.(freedText, 'success');
      if (enginePopoverOpen) void fetchDoctor();
    } catch (e) {
      onToast?.(`释放显存失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
    } finally {
      setVramBusy(false);
    }
  };

  const handleUpdateVramPolicy = async (autoEnabled: boolean, idleSec: number) => {
    setVramPolicyBusy(true);
    try {
      const res = await studioApi.setVramPolicy({
        auto_release_enabled: autoEnabled,
        idle_timeout_sec: idleSec,
      });
      setVramStatus((prev) =>
        prev
          ? {
              ...prev,
              auto_release_enabled: res.auto_release_enabled,
              idle_timeout_sec: res.idle_timeout_sec,
            }
          : prev,
      );
      onToast?.(
        res.auto_release_enabled
          ? `已开启空闲自动释放显存（${res.idle_timeout_sec === 0 ? '生图结束立即释放' : `空闲 ${res.idle_timeout_sec} 秒后`}）`
          : '已暂停空闲自动释放显存',
        'info',
      );
    } catch (e) {
      onToast?.(`更新显存策略失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
    } finally {
      setVramPolicyBusy(false);
    }
  };

  const fetchDoctor = async () => {
    setDoctorLoading(true);
    setDoctorError(null);
    try {
      const rep = await studioApi.getStudioDoctor(backends?.comfyui.base_url);
      setDoctorReport(rep);
    } catch (e) {
      setDoctorError(e instanceof Error ? e.message : String(e));
    } finally {
      setDoctorLoading(false);
    }
  };

  useEffect(() => {
    if (!enginePopoverOpen) return;
    void fetchDoctor();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [enginePopoverOpen]);

  useEffect(() => {
    const onDocClick = (e: MouseEvent) => {
      if (menuRef.current && !menuRef.current.contains(e.target as Node)) {
        setMenuOpen(false);
      }
      if (engineRef.current && !engineRef.current.contains(e.target as Node)) {
        setEnginePopoverOpen(false);
      }
      if (vramRef.current && !vramRef.current.contains(e.target as Node)) {
        setVramPopoverOpen(false);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setMenuOpen(false);
        setEnginePopoverOpen(false);
        setVramPopoverOpen(false);
      }
    };
    document.addEventListener('mousedown', onDocClick);
    window.addEventListener('keydown', onKeyDown);
    return () => {
      document.removeEventListener('mousedown', onDocClick);
      window.removeEventListener('keydown', onKeyDown);
    };
  }, []);

  const totalPages = activeProject?.pages.length ?? 0;
  const mapping = pageMapping(currentPage, activeProject?.pages.find((p) => p.page === currentPage));
  const filteredProjects = projects.filter((p) => {
    if (!query.trim()) return true;
    const q = query.trim().toLowerCase();
    return p.title.toLowerCase().includes(q) || p.id.toLowerCase().includes(q);
  });

  const comfyOnline = Boolean(backends?.comfyui.online);
  const vram = backends?.comfyui.vram;
  const vramUsedGb =
    vramStatus && vramStatus.gpu_available
      ? vramStatus.used_mib / 1024
      : vram
        ? Math.max(0, vram.total_gb - vram.free_gb)
        : 0;
  const vramTotalGb =
    vramStatus && vramStatus.gpu_available ? vramStatus.total_mib / 1024 : vram ? vram.total_gb : 0;
  const vramPct =
    vramStatus && vramStatus.gpu_available && vramStatus.total_mib > 0
      ? Math.min(100, Math.round((vramStatus.used_mib / vramStatus.total_mib) * 100))
      : vramTotalGb > 0
        ? Math.min(100, Math.round((vramUsedGb / vramTotalGb) * 100))
        : 0;
  const vramDotClass =
    vramTotalGb <= 0
      ? 'bg-slate-400'
      : vramPct >= 85
        ? 'bg-rose-500 shadow-[0_0_6px_rgba(244,63,94,0.75)]'
        : vramPct >= 60
          ? 'bg-amber-500'
          : 'bg-emerald-500';
  const isJobActive = activeJob && isActiveGeneration(activeJob);
  const isEasy = studioMode === 'easy';

  return (
    <header className="h-12 min-h-[48px] shrink-0 flex items-center justify-between gap-1.5 px-2.5 xl:px-3 spatial-glass border-b border-studio-border z-[45]">
      {/* Left: Brand + Project Switcher + Easy/Pro Mode + Workspace Mode */}
      <div className="flex items-center gap-1.5 min-w-0">
        <button
          type="button"
          data-testid="brand-launchpad-btn"
          onClick={() => {
            if (onGoHome) {
              playGlassTick(1.06);
              onGoHome();
            }
          }}
          title={activeProject ? '返回 2100 启动台（工程总览）' : 'MangaFlowStudio 2100 启动台'}
          className="flex items-center gap-2 shrink-0 pr-1 py-0.5 rounded-lg hover:bg-studio-surface/80 transition text-left cursor-pointer"
        >
          <div className="w-7 h-7 rounded-lg bg-gradient-to-br from-indigo-500 to-violet-600 flex items-center justify-center shadow-sm">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none">
              <rect x="3" y="3" width="8" height="7" rx="1.5" fill="white" />
              <rect x="13" y="3" width="8" height="11" rx="1.5" fill="white" fillOpacity="0.92" />
              <rect x="3" y="12" width="8" height="9" rx="1.5" fill="white" fillOpacity="0.88" />
              <rect x="13" y="16" width="8" height="5" rx="1.5" fill="white" fillOpacity="0.82" />
            </svg>
          </div>
          <div className="hidden 2xl:flex flex-col leading-none">
            <span className="text-[13px] font-semibold tracking-tight text-studio-text">
              MangaFlowStudio
            </span>
            <span className="text-[10px] text-studio-muted mt-0.5">
              {activeProject ? '点击返回启动台' : isDesktop ? '桌面专业版' : daemon?.mode === 'desktop' ? '本地创作引擎' : 'AI 商业漫改工作台'}
            </span>
          </div>
        </button>

        <div className="h-5 w-px bg-studio-border shrink-0" />

        {/* Project Switcher Dropdown */}
        <div className="relative" ref={menuRef}>
          <button
            type="button"
            data-testid="project-switcher-btn"
            onClick={() => setMenuOpen((o) => !o)}
            className="h-8 px-2 rounded-md bg-studio-surface hover:bg-studio-hover border border-studio-border flex items-center gap-1.5 text-left transition max-w-[116px] lg:max-w-[136px] xl:max-w-[138px] 2xl:max-w-[205px]"
          >
            <FolderOpen className="w-3.5 h-3.5 studio-accent-text shrink-0" />
            <span className="text-[12px] font-medium text-studio-text truncate">
              {activeProject ? activeProject.title : '选择工程…'}
            </span>
            <ChevronDown className="w-3.5 h-3.5 text-studio-muted shrink-0 ml-auto" />
          </button>

          {menuOpen && (
            <div className="absolute left-0 mt-1.5 w-[360px] rounded-xl spatial-popover border border-studio-borderStrong overflow-hidden z-50">
              <div className="p-2 border-b border-studio-border flex items-center gap-1.5">
                <div className="relative flex-1">
                  <Search className="w-3.5 h-3.5 text-studio-muted absolute left-2.5 top-1/2 -translate-y-1/2" />
                  <input
                    type="text"
                    value={query}
                    onChange={(e) => setQuery(e.target.value)}
                    placeholder={`搜索 ${projects.length} 个工程名或目录 ID…`}
                    className="studio-input w-full h-8 pl-8 pr-2.5 text-xs"
                  />
                </div>
                <button
                  type="button"
                  data-testid="new-project-btn"
                  onClick={() => {
                    setMenuOpen(false);
                    onCreateProject();
                  }}
                  className="h-8 px-2.5 rounded-lg studio-soft-indigo-btn text-xs font-medium flex items-center gap-1 shrink-0"
                  title="新建项目（独立剧本/人设/画风/模型配置）"
                >
                  <FolderPlus className="w-3.5 h-3.5" />
                  <span>新建</span>
                </button>
              </div>
              <div className="max-h-[380px] overflow-y-auto studio-scroll p-1.5 space-y-0.5">
                {filteredProjects.length === 0 ? (
                  <div className="py-8 text-center text-xs text-studio-muted">暂无匹配的工程</div>
                ) : (
                  filteredProjects.map((proj) => {
                    const isSelected = activeProject?.id === proj.id;
                    return (
                      <button
                        key={proj.id}
                        type="button"
                        data-glow-card=""
                        onClick={() => {
                          onSelectProject(proj.id);
                          setMenuOpen(false);
                        }}
                        className={`w-full flex items-center gap-2.5 p-2 rounded-lg text-left transition ${
                          isSelected
                            ? 'studio-badge-indigo'
                            : 'hover:bg-studio-surface border border-transparent'
                        }`}
                      >
                        <div className="w-9 h-12 rounded bg-studio-surface border border-studio-border overflow-hidden shrink-0 flex items-center justify-center text-[10px] text-studio-muted">
                          {proj.thumb_url ? (
                            <img src={proj.thumb_url} alt="" className="w-full h-full object-cover" />
                          ) : (
                            <span>P{proj.pages_count}</span>
                          )}
                        </div>
                        <div className="min-w-0 flex-1">
                          <div className="text-[12.5px] font-semibold text-studio-text truncate">
                            {proj.title}
                          </div>
                          <div className="text-[10px] font-mono text-studio-muted truncate mt-0.5">
                            {proj.id}
                          </div>
                          <div className="flex items-center gap-1.5 mt-1 flex-wrap">
                            <span
                              className={`text-[10px] px-1.5 py-0.5 rounded font-medium ${
                                proj.mode === 'manga2manga'
                                  ? 'studio-badge-amber'
                                  : 'studio-badge-indigo'
                              }`}
                            >
                              {proj.mode === 'manga2manga' ? '漫画重绘' : '小说漫改'}
                            </span>
                            <span className="text-[10.5px] text-studio-muted font-mono">
                              {proj.pages_count}页 · {proj.completed_panels}/{proj.total_panels}格
                            </span>
                          </div>
                        </div>
                      </button>
                    );
                  })
                )}
              </div>
            </div>
          )}
        </div>

        {/* Seamless Beginner (新手模式) ↔ Pro Studio (专业模式) Liquid Spring Pill */}
        <div
          title="无缝切换新手引导模式（隐藏底层生图术语，轻松创作漫画）与专业工作台模式（全参数精准精修）"
          className="shrink-0"
        >
          <LiquidTabs<StudioMode>
            containerTestId="studio-mode-toggle"
            value={studioMode}
            onChange={onChangeStudioMode}
            className="h-8 border-studio-borderStrong"
            buttonClassName="h-full px-2 text-[11px] font-semibold"
            options={[
              {
                id: 'easy',
                testId: 'studio-mode-easy',
                icon: <Compass className="w-3 h-3 shrink-0" />,
                label: (
                  <>
                    <span>新手</span>
                    <span className="hidden 2xl:inline">模式</span>
                  </>
                ),
                pillClassName: 'bg-emerald-600 shadow-sm shadow-emerald-600/30',
              },
              {
                id: 'pro',
                testId: 'studio-mode-pro',
                icon: <Sliders className="w-3 h-3 shrink-0" />,
                label: (
                  <>
                    <span>专业</span>
                    <span className="hidden 2xl:inline">模式</span>
                  </>
                ),
                pillClassName: 'bg-indigo-600 shadow-sm shadow-indigo-600/30',
              },
            ]}
          />
        </div>

        {/* 2-Tab Workspace Mode Liquid Spring Switcher: 画布 | 分步流程 */}
        <LiquidTabs<WorkspaceMode>
          value={workspaceMode}
          onChange={onChangeWorkspaceMode}
          className="h-8 shrink-0"
          buttonClassName="h-full px-2 text-[11px]"
          pillClassName="bg-indigo-600 shadow-sm shadow-indigo-600/30"
          options={[
            {
              id: 'canvas',
              testId: 'workspace-mode-canvas',
              title: '可视化漫画画布与嵌字精修',
              icon: <Layers className="w-3.5 h-3.5 shrink-0" />,
              label: '画布',
            },
            {
              id: 'pipeline',
              testId: 'workspace-mode-pipeline',
              title: isEasy
                ? '5 步新手向导式创作流程（导入小说→角色体检→分镜→出图质检→发布）'
                : '7 步拆分式专业漫画创作工作台',
              icon: <GitBranch className="w-3.5 h-3.5 shrink-0" />,
              label: isEasy ? '5步引导' : '分步流程',
            },
          ]}
        />

        {/* Active Project Settings Pill */}
        {activeProject && (
          <button
            type="button"
            data-testid="project-settings-btn"
            onClick={onOpenProjectSettings}
            title="编辑本项目的剧本、人设、画风与默认生图引擎设定"
            className="h-8 px-2 rounded-md bg-studio-surface hover:bg-studio-hover border border-studio-border flex items-center gap-1 text-[11.5px] font-medium text-studio-secondary hover:text-studio-text whitespace-nowrap transition shrink-0"
          >
            <Settings2 className="w-3.5 h-3.5 studio-accent-text" />
            <span className="hidden 2xl:inline">项目设定</span>
            <span className="2xl:hidden">设定</span>
          </button>
        )}

        {/* Global Character Template Library Pill */}
        <button
          type="button"
          data-testid="char-templates-btn"
          onClick={onOpenCharacterTemplates}
          title="打开跨项目全局人设模板库（含抗漂移体检、参考图与跨项目一键复用）"
          className="h-8 px-2 rounded-md bg-studio-surface hover:bg-studio-hover border border-studio-border flex items-center gap-1 text-[11.5px] font-medium text-studio-secondary hover:text-studio-text whitespace-nowrap transition shrink-0"
        >
          <BookMarked className="w-3.5 h-3.5 studio-accent-text" />
          <span className="hidden 2xl:inline">模板库</span>
          <span className="2xl:hidden">模板</span>
        </button>

        {/* Page Navigation Pill (Canvas mode) */}
        {activeProject && totalPages > 0 && workspaceMode === 'canvas' && (
          <div
            data-testid="topbar-page-nav"
            className="h-8 rounded-md bg-studio-surface border border-studio-border flex items-center shrink-0"
          >
            <button
              type="button"
              title="上一页"
              disabled={currentPage <= 1}
              onClick={() => onSelectPage(Math.max(1, currentPage - 1))}
              className="w-5 h-full flex items-center justify-center text-studio-secondary hover:text-studio-text disabled:opacity-35 transition"
            >
              <ChevronLeft className="w-3.5 h-3.5" />
            </button>
            <span className="px-1 text-[12px] tabular-nums font-medium text-studio-text whitespace-nowrap"
              title={mapping?.label}>
              {mapping ? <span className="flex flex-col items-center leading-[12px]">
                <span className="studio-accent-text">{mapping.source}</span>
                <span>→ 工程 P{currentPage}/{totalPages}</span>
              </span> : `P${currentPage}/${totalPages}`}
            </span>
            <button
              type="button"
              title="下一页"
              disabled={currentPage >= totalPages}
              onClick={() => onSelectPage(Math.min(totalPages, currentPage + 1))}
              className="w-5 h-full flex items-center justify-center text-studio-secondary hover:text-studio-text disabled:opacity-35 transition"
            >
              <ChevronRight className="w-3.5 h-3.5" />
            </button>
          </div>
        )}
      </div>

      {/* Center: Hero Generate CTA + Incremental Continue + Publish Export + Live Progress */}
      <div className="flex items-center gap-1.5 shrink-0">
        {activeProject && (
          <button
            type="button"
            data-testid="continue-pages-btn"
            onClick={onOpenContinuePages}
            title="沿用本项目设定，继续生成后续几页或单独重绘指定页"
            className="h-8 px-2 rounded-lg studio-badge-emerald hover:brightness-110 text-[11.5px] font-semibold flex items-center gap-1 whitespace-nowrap transition active:scale-[0.98]"
          >
            <FastForward className="w-3.5 h-3.5" />
            <span>续写</span>
          </button>
        )}

        <button
          type="button"
          data-testid="hero-generate-btn"
          onClick={onOpenWizard}
          className="h-8 px-2.5 rounded-lg bg-gradient-to-r from-indigo-600 to-violet-600 hover:from-indigo-500 hover:to-violet-500 text-white text-[11.5px] font-semibold flex items-center gap-1 whitespace-nowrap spatial-cta-energy"
        >
          <Sparkles className="w-3.5 h-3.5" />
          <span>{isEasy ? '创作漫画' : '一键生成'}</span>
        </button>

        {activeProject && (
          <button
            type="button"
            data-testid="open-export-modal-btn"
            onClick={onOpenExportModal}
            title="打开多格式发布中心（高清印刷 PDF / 手机条漫 PNG / 通用漫画包 CBZ）"
            className="h-8 px-2 rounded-lg studio-soft-indigo-btn text-[11.5px] font-semibold flex items-center gap-1 whitespace-nowrap transition"
          >
            <Download className="w-3.5 h-3.5" />
            <span className="hidden lg:inline">发布导出</span>
            <span className="lg:hidden">导出</span>
          </button>
        )}

        <button
          type="button"
          data-testid="live-progress-btn"
          onClick={onOpenProgress}
          className={`h-8 px-2 rounded-lg text-[11.5px] font-medium flex items-center gap-1 whitespace-nowrap transition ${
            isJobActive
              ? 'studio-badge-emerald'
              : 'bg-studio-surface hover:bg-studio-hover border border-studio-border text-studio-secondary hover:text-studio-text'
          }`}
        >
          <Activity className={`w-3.5 h-3.5 ${isJobActive ? 'animate-pulse' : ''}`} />
          <span>{isJobActive ? `${activeJob.overall_pct}%` : '进度'}</span>
        </button>
      </div>

      {/* Right: 2100 Spatial Command Deck Trigger (⌘K) + Live VRAM + Engine Doctor + AI/MCP + Theme */}
      <div className="flex items-center gap-1 shrink-0">
        {onOpenCommandPalette && (
          <button
            type="button"
            data-testid="topbar-cmdk-btn"
            onClick={onOpenCommandPalette}
            title="打开 2100 空间指令台：极速搜索 30+ 创作动作、跳转页面与切换工程 (Ctrl+K)"
            className="h-7 px-1.5 rounded-md bg-studio-surface hover:bg-studio-hover border border-indigo-500/40 hover:border-indigo-400/75 hover:shadow-[0_0_12px_rgba(99,102,241,0.28)] flex items-center gap-1 text-[11px] font-medium text-studio-text whitespace-nowrap transition active:scale-[0.97]"
          >
            <Command className="w-3 h-3 studio-accent-text shrink-0" />
            <span className="hidden 2xl:inline text-[10.5px]">指令</span>
            <span className="font-mono text-[10px] opacity-85">
              <span className="hidden 2xl:inline">⌘</span>K
            </span>
          </button>
        )}

        {/* Live GPU VRAM Guard Pill & Popover */}
        <div className="relative" ref={vramRef}>
          <button
            type="button"
            data-testid="vram-status-btn"
            onClick={() => {
              setEnginePopoverOpen(false);
              setVramPopoverOpen((o) => !o);
            }}
            title={
              vramStatus?.gpu_available
                ? `${vramStatus.gpu_name} · 已用 ${vramUsedGb.toFixed(1)}/${vramTotalGb.toFixed(0)} GB (${vramPct}%) — 点击一键释放显存或设置空闲自动释放`
                : 'GPU 显存守护与一键释放（点击查看状态）'
            }
            className="h-7 px-1.5 rounded-md bg-studio-surface hover:bg-studio-hover border border-studio-border flex items-center gap-1 text-[11px] text-studio-text whitespace-nowrap transition active:scale-[0.97]"
          >
            <span className={`w-1.5 h-1.5 rounded-full shrink-0 ${vramDotClass} ${vramTotalGb > 0 ? 'animate-pulse' : ''}`} />
            <Gauge className="w-3 h-3 opacity-75 hidden xl:block shrink-0" />
            <span className="font-mono tabular-nums font-medium">
              <span className="hidden 2xl:inline">VRAM </span>
              {vramTotalGb > 0
                ? `${vramUsedGb.toFixed(1)}/${Math.round(vramTotalGb)}G`
                : '0G'}
            </span>
          </button>

          {vramPopoverOpen && (
            <div
              data-testid="vram-status-popover"
              className="absolute right-0 mt-1.5 w-[320px] max-w-[calc(100vw-24px)] rounded-xl spatial-popover border border-studio-borderStrong p-3.5 space-y-3 z-50 text-xs"
            >
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-1.5 min-w-0">
                  <Gauge className="w-4 h-4 studio-accent-text shrink-0" />
                  <span className="font-semibold text-studio-text truncate">GPU 显存守护</span>
                </div>
                <span
                  className={`px-1.5 py-0.5 rounded-full text-[10px] font-semibold shrink-0 ${
                    vramStatus?.comfyui_reachable || comfyOnline
                      ? 'studio-badge-emerald'
                      : 'studio-badge-neutral'
                  }`}
                >
                  {vramStatus?.comfyui_reachable || comfyOnline ? 'ComfyUI 在线' : 'ComfyUI 离线'}
                </span>
              </div>

              <div className="rounded-lg bg-studio-surface border border-studio-border p-2.5 space-y-2">
                <div className="flex items-center justify-between gap-2 text-[11px]">
                  <span className="font-medium text-studio-text truncate">
                    {vramStatus?.gpu_name || vram?.device || '未检测到本地 NVIDIA GPU'}
                  </span>
                  <span className="font-mono font-semibold text-studio-text shrink-0">
                    {vramStatus?.gpu_available
                      ? `${vramStatus.used_mib} / ${vramStatus.total_mib} MiB`
                      : vramTotalGb > 0
                        ? `${vramUsedGb.toFixed(1)} / ${vramTotalGb.toFixed(1)} GB`
                        : '0 MiB'}
                  </span>
                </div>
                <div className="h-2 rounded-full bg-studio-app overflow-hidden border border-studio-border/60">
                  <div
                    className={`h-full transition-all duration-300 ${
                      vramPct >= 85 ? 'bg-rose-500' : vramPct >= 60 ? 'bg-amber-500' : 'bg-emerald-500'
                    }`}
                    style={{ width: `${Math.max(2, vramPct)}%` }}
                  />
                </div>
                <div className="flex items-center justify-between text-[10.5px] text-studio-muted">
                  <span>显存占用率 {vramPct}%</span>
                  <span>
                    {vramStatus?.gpu_available
                      ? `空闲 ${(vramStatus.free_mib / 1024).toFixed(1)} GB`
                      : '动态漫画/配音导出占 0 显存'}
                  </span>
                </div>
              </div>

              <button
                type="button"
                data-testid="vram-release-btn"
                title="调用 ComfyUI /free 卸载显存模型"
                disabled={vramBusy}
                onClick={() => void handleReleaseVram()}
                className="w-full h-8 rounded-lg bg-emerald-700 hover:bg-emerald-600 text-white text-xs font-semibold flex items-center justify-center gap-1.5 shadow-sm disabled:opacity-50 transition"
              >
                {vramBusy ? (
                  <Loader2 className="w-3.5 h-3.5 animate-spin" />
                ) : (
                  <Trash2 className="w-3.5 h-3.5" />
                )}
                <span>{vramBusy ? '正在卸载模型释放显存…' : '一键释放显存'}</span>
              </button>

              <div className="rounded-lg bg-studio-surface border border-studio-border p-2.5 space-y-2">
                <label className="flex items-center justify-between gap-2 cursor-pointer">
                  <span className="text-[11.5px] font-medium text-studio-text">空闲自动释放显存</span>
                  <input
                    type="checkbox"
                    data-testid="vram-auto-release-toggle"
                    disabled={vramPolicyBusy}
                    checked={vramStatus ? vramStatus.auto_release_enabled : true}
                    onChange={(e) =>
                      void handleUpdateVramPolicy(
                        e.target.checked,
                        vramStatus?.idle_timeout_sec ?? 120,
                      )
                    }
                    className="accent-indigo-500 rounded w-4 h-4"
                  />
                </label>
                <div className="flex items-center justify-between gap-2 text-[11px]">
                  <span className="text-studio-muted">生图完成后等待</span>
                  <select
                    data-testid="vram-idle-timeout-select"
                    disabled={vramPolicyBusy || !(vramStatus ? vramStatus.auto_release_enabled : true)}
                    value={vramStatus?.idle_timeout_sec ?? 120}
                    onChange={(e) =>
                      void handleUpdateVramPolicy(
                        vramStatus ? vramStatus.auto_release_enabled : true,
                        Number(e.target.value),
                      )
                    }
                    className="studio-select h-7 px-2 text-[11px] font-mono disabled:opacity-50"
                  >
                    <option value={0}>立即释放 (0秒)</option>
                    <option value={60}>60 秒</option>
                    <option value={120}>120 秒 (默认)</option>
                    <option value={300}>300 秒</option>
                  </select>
                </div>
                {vramStatus?.last_released_at && (
                  <div className="text-[10px] text-studio-muted font-mono">
                    上次释放：{vramStatus.last_released_at}
                  </div>
                )}
              </div>
            </div>
          )}
        </div>

        <div className="relative" ref={engineRef}>
          <button
            type="button"
            data-testid="engine-status-btn"
            onClick={() => {
              setVramPopoverOpen(false);
              setEnginePopoverOpen((o) => !o);
            }}
            className={`h-7 rounded-md border flex items-center divide-x divide-studio-border text-[11px] cursor-pointer transition ${
              comfyOnline
                ? 'bg-studio-surface hover:bg-studio-hover border-studio-border'
                : 'studio-badge-amber hover:opacity-95'
            }`}
            title="点击查看生图引擎状态或重新检测 ComfyUI 连接"
          >
            <div className="px-1.5 h-full flex items-center gap-1 whitespace-nowrap">
              <span className="relative flex h-2 w-2 items-center justify-center shrink-0">
                {comfyOnline && (
                  <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-emerald-400 opacity-55" />
                )}
                <span
                  className={`relative inline-flex w-1.5 h-1.5 rounded-full ${
                    comfyOnline
                      ? 'bg-emerald-500 shadow-[0_0_6px_rgba(16,185,129,0.75)]'
                      : 'bg-amber-500'
                  }`}
                />
              </span>
              <Cpu className="w-3 h-3 opacity-80 hidden xl:block" />
              <span className="font-medium">
                {comfyOnline ? 'ComfyUI' : '离线'}
              </span>
              {comfyOnline && vram && (
                <span className="hidden 2xl:inline text-[10px] font-mono opacity-80">
                  · 空闲 {vram.free_gb.toFixed(0)}GB
                </span>
              )}
            </div>
          </button>

          {enginePopoverOpen && (
            <div
              data-testid="engine-status-popover"
              className="absolute right-0 mt-1.5 w-[380px] max-w-[calc(100vw-24px)] max-h-[82vh] overflow-y-auto studio-scroll rounded-xl spatial-popover border border-studio-borderStrong p-3.5 space-y-2.5 z-50 text-xs"
            >
              {/* Studio Doctor Header */}
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-1.5 min-w-0">
                  <Stethoscope className="w-4 h-4 studio-accent-text shrink-0" />
                  <span className="font-semibold text-studio-text truncate">工作台环境体检</span>
                  {doctorReport && (
                    <span
                      data-testid="studio-doctor-health-badge"
                      className={`px-1.5 py-0.5 rounded-full text-[10px] font-semibold shrink-0 ${
                        doctorReport.health_level === 'green'
                          ? 'studio-badge-emerald'
                          : doctorReport.health_level === 'amber'
                            ? 'studio-badge-amber'
                            : 'studio-badge-rose'
                      }`}
                    >
                      {doctorReport.health_level === 'green'
                        ? '全部就绪'
                        : doctorReport.health_level === 'amber'
                          ? '可创作 · 有可选优化'
                          : '存在阻塞项'}
                    </span>
                  )}
                </div>
                <button
                  type="button"
                  data-testid="engine-recheck-btn"
                  disabled={checkingEngine || doctorLoading}
                  onClick={async () => {
                    setCheckingEngine(true);
                    try {
                      await Promise.all([
                        onRefreshBackends ? onRefreshBackends() : Promise.resolve(),
                        fetchDoctor(),
                      ]);
                    } finally {
                      setCheckingEngine(false);
                    }
                  }}
                  className="h-6 px-2 rounded-md studio-soft-indigo-btn text-[11px] font-medium flex items-center gap-1 disabled:opacity-50 shrink-0"
                >
                  <RefreshCw className={`w-3 h-3 ${checkingEngine || doctorLoading ? 'animate-spin' : ''}`} />
                  <span>{checkingEngine || doctorLoading ? '体检中…' : '重新体检'}</span>
                </button>
              </div>

              {/* Studio Doctor Checklist */}
              <div data-testid="studio-doctor-panel" className="space-y-2">
                {doctorReport ? (
                  <>
                    <div className="rounded-lg bg-studio-surface/90 border border-studio-border px-2.5 py-1.5 text-[11px] text-studio-secondary leading-relaxed">
                      {doctorReport.summary}
                    </div>
                    <div className="space-y-1.5">
                      {doctorReport.checks.map((chk) => {
                        const isOk = chk.status === 'ok';
                        const isWarn = chk.status === 'warn';
                        return (
                          <div
                            key={chk.id}
                            data-testid={`studio-doctor-check-${chk.id}`}
                            className="rounded-lg bg-studio-surface border border-studio-border p-2 space-y-1"
                          >
                            <div className="flex items-center justify-between gap-2">
                              <span className="font-medium text-studio-text flex items-center gap-1.5 min-w-0 truncate">
                                {isOk ? (
                                  <CheckCircle2 className="w-3.5 h-3.5 text-emerald-500 shrink-0" />
                                ) : isWarn ? (
                                  <AlertTriangle className="w-3.5 h-3.5 text-amber-500 shrink-0" />
                                ) : (
                                  <XCircle className="w-3.5 h-3.5 text-rose-500 shrink-0" />
                                )}
                                <span className="truncate">{chk.title}</span>
                              </span>
                              <span
                                className={`px-1.5 py-0.5 rounded text-[9.5px] font-semibold shrink-0 ${
                                  isOk
                                    ? 'studio-badge-emerald'
                                    : isWarn
                                      ? 'studio-badge-amber'
                                      : 'studio-badge-rose'
                                }`}
                              >
                                {isOk ? '正常' : isWarn ? '可选' : '需处理'}
                              </span>
                            </div>
                            <div className="text-[10.5px] text-studio-secondary leading-snug">
                              {chk.detail}
                            </div>
                            {chk.fix_hint && (
                              <div className="text-[10px] studio-badge-amber rounded px-2 py-1 leading-snug">
                                建议：{chk.fix_hint}
                              </div>
                            )}
                          </div>
                        );
                      })}
                    </div>
                  </>
                ) : doctorLoading ? (
                  <div className="py-5 flex items-center justify-center gap-2 text-studio-muted">
                    <Loader2 className="w-4 h-4 animate-spin studio-accent-text" />
                    <span>正在执行工作台 9 项环境自检…</span>
                  </div>
                ) : (
                  <div className="rounded-lg bg-studio-surface border border-studio-border p-2.5 space-y-1">
                    <div className="flex items-center justify-between">
                      <span className="font-medium text-studio-text flex items-center gap-1.5">
                        <span className={`w-2 h-2 rounded-full ${comfyOnline ? 'bg-emerald-500' : 'bg-amber-500'}`} />
                        本地 ComfyUI
                      </span>
                      <span className={`px-1.5 py-0.5 rounded text-[10px] font-medium ${comfyOnline ? 'studio-badge-emerald' : 'studio-badge-amber'}`}>
                        {comfyOnline ? '在线就绪' : '未连接'}
                      </span>
                    </div>
                    <div className="text-[10.5px] font-mono text-studio-muted truncate">
                      {backends?.comfyui.base_url || 'http://127.0.0.1:8088'}
                    </div>
                    {doctorError && (
                      <div className="text-[10px] text-amber-500">体检接口暂不可用：{doctorError}</div>
                    )}
                  </div>
                )}

                <div className="rounded-lg bg-studio-app/70 border border-studio-border px-2.5 py-2 flex items-center justify-between gap-2 text-[10.5px]">
                  <div className="min-w-0">
                    <div className="font-medium text-studio-text truncate">
                      {vramStatus?.gpu_name || vram?.device || 'GPU 显存守护'}
                    </div>
                    <div className="font-mono text-studio-muted">
                      {vramStatus?.gpu_available
                        ? `已用 ${vramStatus.used_mib} / ${vramStatus.total_mib} MiB (${vramPct}%)`
                        : vram
                          ? `空闲 ${vram.free_gb.toFixed(1)}/${vram.total_gb.toFixed(1)} GB`
                          : '导出动态漫画与 AI 配音均占 0 本地显存'}
                    </div>
                  </div>
                  <button
                    type="button"
                    data-testid="doctor-vram-release-btn"
                    disabled={vramBusy}
                    onClick={() => void handleReleaseVram()}
                    className="h-7 px-2.5 rounded-md bg-emerald-600 hover:bg-emerald-500 text-white text-[11px] font-semibold flex items-center gap-1 shrink-0 disabled:opacity-50 transition"
                  >
                    {vramBusy ? (
                      <Loader2 className="w-3 h-3 animate-spin" />
                    ) : (
                      <Trash2 className="w-3 h-3" />
                    )}
                    <span>释放显存</span>
                  </button>
                </div>
              </div>
            </div>
          )}
        </div>

        {/* Subtle Language Track Badge when project has multiple localized tracks */}
        {activeProject &&
          onOpenLocalization &&
          ((activeProject.available_languages && activeProject.available_languages.length > 1) ||
            (activeProject.active_language && activeProject.active_language !== 'zh')) && (
            <button
              type="button"
              data-testid="topbar-language-badge"
              onClick={onOpenLocalization}
              title="多语出海音轨已启用 — 点击管理多语翻译或切换语言版本"
              className="h-7 px-2 rounded-md studio-badge-indigo text-[11px] font-bold flex items-center gap-1 whitespace-nowrap transition"
            >
              <Globe2 className="w-3 h-3 shrink-0" />
              <span>{(activeProject.active_language || 'zh').toUpperCase()}</span>
            </button>
          )}

        {/* Immersive Reader Mode Quick Icon Button (V) — 2xl+ (compact widths already have 阅读 right below in QA ribbon!) */}
        {activeProject && totalPages > 0 && onOpenReader && (
          <button
            type="button"
            data-testid="topbar-reader-btn"
            onClick={onOpenReader}
            title="沉浸阅读模式 — 实体双页对开 / 单页 / 手机条漫预览 (快捷键 V)"
            className="hidden 2xl:flex w-7 h-7 rounded-md bg-studio-surface hover:bg-studio-hover border border-studio-border items-center justify-center text-studio-secondary hover:text-studio-text transition"
          >
            <BookOpen className="w-3.5 h-3.5 studio-accent-text" />
          </button>
        )}

        {/* AI / MCP Live WS button (Prominent in Pro Mode) */}
        {!isEasy && (
          <button
            type="button"
            data-testid="ai-bridge-btn"
            onClick={onOpenAiBridge}
            title={`AI / MCP / CLI 实时协同控制中心 (${daemon?.tools_count || 93} 个命令总线工具)`}
            className={`h-7 px-2 rounded-md flex items-center gap-1 text-[11px] font-medium whitespace-nowrap transition ${
              wsConnected
                ? 'studio-soft-indigo-btn'
                : 'bg-studio-surface border border-studio-border text-studio-muted hover:text-studio-text'
            }`}
          >
            <Radio className={`w-3 h-3 ${wsConnected ? 'text-emerald-500 animate-pulse' : 'text-slate-400'}`} />
            <span className="hidden xl:inline">AI / MCP</span>
            <span className="xl:hidden">MCP</span>
          </button>
        )}

        {/* Keyboard Shortcuts & Guide (?) */}
        <button
          type="button"
          data-testid="shortcuts-help-btn"
          onClick={onOpenShortcuts}
          title="快捷键与新手/专业模式指南 (按 ? 打开)"
          className="w-7 h-7 rounded-md bg-studio-surface hover:bg-studio-hover border border-studio-border flex items-center justify-center text-studio-secondary hover:text-studio-text transition"
        >
          <HelpCircle className="w-3.5 h-3.5" />
        </button>

        {/* Project 2100 Tactile Spatial Soundscape Mute/Unmute Toggle */}
        <button
          type="button"
          data-testid="sound-toggle-btn"
          onClick={() => {
            const next = !soundOn;
            setSoundEnabled(next);
            setSoundOn(next);
            if (next) playGlassTick(1.15);
          }}
          title={soundOn ? '空间微交互音效：开（点击静音）' : '空间微交互音效：静音（点击开启）'}
          className={`w-7 h-7 rounded-md border flex items-center justify-center transition active:scale-[0.95] ${
            soundOn
              ? 'bg-studio-surface hover:bg-studio-hover border-studio-border text-studio-secondary hover:text-studio-text'
              : 'bg-studio-surface/60 border-studio-border text-studio-muted'
          }`}
        >
          {soundOn ? <Volume2 className="w-3.5 h-3.5 studio-accent-text" /> : <VolumeX className="w-3.5 h-3.5 opacity-60" />}
        </button>

        {/* Theme Toggle */}
        <button
          type="button"
          data-testid="theme-toggle-btn"
          onClick={onToggleTheme}
          title={theme === 'dark' ? '切换浅色纸张主题 (Daylight Paper)' : '切换深色暗曜石主题 (Obsidian Slate)'}
          className="w-7 h-7 rounded-md bg-studio-surface hover:bg-studio-hover border border-studio-border flex items-center justify-center text-studio-secondary hover:text-studio-text transition"
        >
          {theme === 'dark' ? <Sun className="w-3.5 h-3.5" /> : <Moon className="w-3.5 h-3.5" />}
        </button>
      </div>
    </header>
  );
};
