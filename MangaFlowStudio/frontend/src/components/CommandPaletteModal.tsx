import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  BookOpen,
  Command,
  Compass,
  Download,
  Film,
  FolderOpen,
  Gauge,
  GitBranch,
  Globe2,
  HelpCircle,
  Layers,
  Moon,
  Paintbrush,
  Palette,
  Pin,
  Radio,
  ScanEye,
  Search,
  Settings2,
  Sliders,
  Sparkles,
  Stethoscope,
  Sun,
  Trash2,
  Wand2,
  X,
} from 'lucide-react';
import type { ProjectDetail, ProjectSummary, StudioMode, ThemeMode, WorkspaceMode } from '../types/studio';

export interface CommandPaletteAction {
  id: string;
  group: '创作与画布' | '动态漫画与出版' | '质检与显存引擎' | '视图与外观' | '页面直达' | '切换工程';
  title: string;
  subtitle?: string;
  keywords?: string;
  shortcut?: string;
  icon: React.ReactNode;
  thumbUrl?: string;
  badge?: string;
  run: () => void;
}

interface CommandPaletteModalProps {
  open: boolean;
  projects: ProjectSummary[];
  activeProject: ProjectDetail | null;
  currentPage: number;
  studioMode: StudioMode;
  workspaceMode: WorkspaceMode;
  theme: ThemeMode;
  hasSourcePage: boolean;
  onClose: () => void;
  onSelectProject: (projectId: string) => void;
  onSelectPage: (page: number) => void;
  onOpenWizard: () => void;
  onOpenWizardRedraw: () => void;
  onToggleWorkspaceMode: () => void;
  onToggleStudioMode: () => void;
  onToggleTheme: () => void;
  onOpenReader: () => void;
  onOpenFilmstripWall: () => void;
  onTogglePinboard: () => void;
  onToggleSourceCompare: () => void;
  onOpenExportModal: () => void;
  onOpenLocalization: () => void;
  onRunPageQa: () => void;
  onAutoPopulateLiving: () => void;
  onReleaseVram: () => void;
  onOpenProjectSettings: () => void;
  onOpenCharacterTemplates: () => void;
  onOpenStyleTemplates?: () => void;
  onOpenAiBridge: () => void;
  onOpenShortcuts: () => void;
  onOpenInpaint: () => void;
}

export const CommandPaletteModal: React.FC<CommandPaletteModalProps> = ({
  open,
  projects,
  activeProject,
  currentPage,
  studioMode,
  workspaceMode,
  theme,
  hasSourcePage,
  onClose,
  onSelectProject,
  onSelectPage,
  onOpenWizard,
  onOpenWizardRedraw,
  onToggleWorkspaceMode,
  onToggleStudioMode,
  onToggleTheme,
  onOpenReader,
  onOpenFilmstripWall,
  onTogglePinboard,
  onToggleSourceCompare,
  onOpenExportModal,
  onOpenLocalization,
  onRunPageQa,
  onAutoPopulateLiving,
  onReleaseVram,
  onOpenProjectSettings,
  onOpenCharacterTemplates,
  onOpenStyleTemplates,
  onOpenAiBridge,
  onOpenShortcuts,
  onOpenInpaint,
}) => {
  const [query, setQuery] = useState('');
  const [activeIdx, setActiveIdx] = useState(0);
  const inputRef = useRef<HTMLInputElement>(null);
  const listRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (open) {
      setQuery('');
      setActiveIdx(0);
      window.setTimeout(() => inputRef.current?.focus(), 20);
    }
  }, [open]);

  const actions = useMemo<CommandPaletteAction[]>(() => {
    const base: CommandPaletteAction[] = [
      {
        id: 'act-wizard-novel',
        group: '创作与画布',
        title: '一键小说漫改向导',
        subtitle: '拖入小说/选示范短篇，自动分镜出图',
        keywords: 'novel create generate new wizard 创作 生成 新建',
        shortcut: 'W',
        icon: <Sparkles className="w-4 h-4 studio-accent-text" />,
        badge: '旗舰',
        run: onOpenWizard,
      },
      {
        id: 'act-wizard-redraw',
        group: '创作与画布',
        title: '商业漫画重绘工作室 (原作草稿→全彩精绘)',
        subtitle: '上传多话 PDF/MOBI/CBZ，按章切片与 4 大重绘模式',
        keywords: 'redraw comic pdf mobi opm 重绘 上色 一拳超人',
        icon: <BookOpen className="w-4 h-4 studio-amber-text" />,
        badge: '重绘',
        run: onOpenWizardRedraw,
      },
      ...(hasSourcePage
        ? [
            {
              id: 'act-source-compare',
              group: '创作与画布' as const,
              title: '开启 / 关闭「原漫对照模式」',
              subtitle: `滑块或并排对比第 ${currentPage} 页原作漫画与商业重绘`,
              keywords: 'compare source split slider 对照 原漫 滑块',
              icon: <BookOpen className="w-4 h-4 studio-amber-text" />,
              run: onToggleSourceCompare,
            },
          ]
        : []),
      {
        id: 'act-inpaint',
        group: '创作与画布',
        title: '涂抹局部精修',
        subtitle: '画笔涂抹精细修复局部五官、服饰或任意本地图像',
        keywords: 'inpaint brush mask repair 涂抹 局部重绘',
        shortcut: 'I',
        icon: <Paintbrush className="w-4 h-4 studio-rose-text" />,
        run: onOpenInpaint,
      },
      {
        id: 'act-char-templates',
        group: '创作与画布',
        title: '全局角色模板库 (含抗漂移体检)',
        subtitle: '跨作品复用角色三视图、服装锚点与生图参数',
        keywords: 'character template bible drift 角色 模板 设定',
        icon: <Wand2 className="w-4 h-4 studio-accent-text" />,
        run: onOpenCharacterTemplates,
      },
      ...(onOpenStyleTemplates
        ? [
            {
              id: 'act-style-templates',
              group: '创作与画布' as const,
              title: '画风模板库 (12+ 主流漫风 & 自定义配方)',
              subtitle: '一键切换日漫黑白/水彩/条漫/国风/美漫/欧漫/赛博等画风并管理自定义模板',
              keywords: 'style template preset lora comic 画风 模板 风格 配方',
              icon: <Palette className="w-4 h-4 text-violet-500" />,
              badge: '12+画风',
              run: onOpenStyleTemplates,
            },
          ]
        : []),
      {
        id: 'act-project-settings',
        group: '创作与画布',
        title: '工程设定与生图引擎配置',
        subtitle: '修改作品标题、角色设定集、画风预设与默认模型',
        keywords: 'settings config project 设定 配置 工程',
        icon: <Settings2 className="w-4 h-4 text-studio-secondary" />,
        run: onOpenProjectSettings,
      },

      // Dynamic Manga & Publishing
      {
        id: 'act-reader',
        group: '动态漫画与出版',
        title: '沉浸阅读器 (实体双页 / 单页 / 条漫 / 动态漫画)',
        subtitle: '开启原位动态分格与沉浸式漫画阅读体验',
        keywords: 'reader spread webtoon animatic living 阅读 双页 条漫 动态',
        shortcut: 'V',
        icon: <BookOpen className="w-4 h-4 studio-accent-text" />,
        badge: '沉浸',
        run: onOpenReader,
      },
      {
        id: 'act-export-mp4',
        group: '动态漫画与出版',
        title: '商业出版中心 (动态漫画 MP4 + AI 配音 / PDF / 条漫 / CBZ / HTML5)',
        subtitle: '零本地显存导出 5 大格式，含分角色声线与云端 AI 动态格',
        keywords: 'export publish mp4 pdf cbz webtoon html5 tts 导出 发布 配音 视频',
        icon: <Download className="w-4 h-4 studio-emerald-text" />,
        badge: '5格式',
        run: onOpenExportModal,
      },
      {
        id: 'act-auto-living',
        group: '动态漫画与出版',
        title: '一键全本智能分配「✨ 动态格子」',
        subtitle: '按每页氛围自动点亮 1–2 个高光动态主格（0 点数 · 0 显存）',
        keywords: 'living panel auto populate animatic 动态格 动态漫画 智能',
        icon: <Sparkles className="w-4 h-4 studio-amber-text" />,
        run: onAutoPopulateLiving,
      },
      {
        id: 'act-localization',
        group: '动态漫画与出版',
        title: '一键多语出海中心 (中 / EN / 日 / 한)',
        subtitle: '无损保留原版气泡，一键翻译重排与多语出版',
        keywords: 'translate localization english japanese korean language 翻译 出海 多语',
        icon: <Globe2 className="w-4 h-4 studio-accent-text" />,
        run: onOpenLocalization,
      },

      // QA & VRAM Engine
      {
        id: 'act-page-qa',
        group: '质检与显存引擎',
        title: `执行第 ${currentPage} 页四维 AI 视觉质检`,
        subtitle: '体检面部、全身关节、服饰道具、场景光影健康分',
        keywords: 'qa audit visual check repair 质检 体检 修复',
        icon: <ScanEye className="w-4 h-4 studio-emerald-text" />,
        run: onRunPageQa,
      },
      {
        id: 'act-filmstrip',
        group: '质检与显存引擎',
        title: '全书分镜总览墙 (3D 悬停卡片 + 全书质检)',
        subtitle: '鸟瞰全书所有分镜页，一键跳转待修画格',
        keywords: 'filmstrip wall overview grid 分镜墙 全书墙 总览',
        shortcut: 'G',
        icon: <Film className="w-4 h-4 studio-accent-text" />,
        run: onOpenFilmstripWall,
      },
      {
        id: 'act-release-vram',
        group: '质检与显存引擎',
        title: '立即释放本地 GPU 显存',
        subtitle: '卸载闲置生图模型与缓存，保持显存清爽',
        keywords: 'vram gpu free memory release 显存 释放 清理',
        icon: <Trash2 className="w-4 h-4 studio-emerald-text" />,
        run: onReleaseVram,
      },
      {
        id: 'act-ai-bridge',
        group: '质检与显存引擎',
        title: '开发者命令桥接 (99 项指令)',
        subtitle: '查看实时 WebSocket 协同与 OpenAI / Gemini / MCP Schema',
        keywords: 'ai mcp cli tools bridge command bus 命令 工具',
        icon: <Radio className="w-4 h-4 studio-accent-text" />,
        run: onOpenAiBridge,
      },

      // View & Appearance
      {
        id: 'act-pinboard',
        group: '视图与外观',
        title: '展开 / 收起浮动角色人设对照板',
        subtitle: '作画精修时随时对照角色三视图与服饰锚点',
        keywords: 'pinboard character reference 人设板 钉板 参考图',
        shortcut: 'R',
        icon: <Pin className="w-4 h-4 studio-accent-text" />,
        run: onTogglePinboard,
      },
      {
        id: 'act-toggle-workspace',
        group: '视图与外观',
        title: workspaceMode === 'canvas' ? '切换至「向导式分步工作流」' : '切换至「可视化漫画画布」',
        subtitle: '在全画布精修与分步管线之间无缝切换',
        keywords: 'workspace canvas pipeline 画布 分步 流程',
        icon: workspaceMode === 'canvas' ? <GitBranch className="w-4 h-4 studio-accent-text" /> : <Layers className="w-4 h-4 studio-accent-text" />,
        run: onToggleWorkspaceMode,
      },
      {
        id: 'act-toggle-studio-mode',
        group: '视图与外观',
        title: studioMode === 'easy' ? '切换至「专业工作台模式 (Pro)」' : '切换至「新手引导模式 (Easy)」',
        subtitle: studioMode === 'easy' ? '解锁全部模型、LoRA、CFG、MCP 与底层参数' : '折叠复杂参数，专注 5 步轻松创作漫画',
        keywords: 'easy pro mode novice 新手 专业 模式',
        icon: studioMode === 'easy' ? <Sliders className="w-4 h-4 studio-accent-text" /> : <Compass className="w-4 h-4 studio-emerald-text" />,
        run: onToggleStudioMode,
      },
      {
        id: 'act-toggle-theme',
        group: '视图与外观',
        title: theme === 'dark' ? '切换「白瓷日光光学主题 (Light)」' : '切换「暗曜石空间玻璃主题 (Dark)」',
        subtitle: 'WCAG AA 高对比度双光学视觉引擎',
        keywords: 'theme dark light daylight obsidian 主题 浅色 深色 光学',
        icon: theme === 'dark' ? <Sun className="w-4 h-4 studio-amber-text" /> : <Moon className="w-4 h-4 studio-accent-text" />,
        run: onToggleTheme,
      },
      {
        id: 'act-shortcuts',
        group: '视图与外观',
        title: '快捷键速查与新手 4 步交互导览',
        subtitle: '查看全部画布快捷键与重新播放功能导览',
        keywords: 'shortcuts help guide tour 快捷键 帮助 导览',
        shortcut: '?',
        icon: <HelpCircle className="w-4 h-4 text-studio-secondary" />,
        run: onOpenShortcuts,
      },
    ];

    // Direct Page Jump entries for active project
    if (activeProject && activeProject.pages.length > 0) {
      for (const pg of activeProject.pages) {
        base.push({
          id: `page-${pg.page}`,
          group: '页面直达',
          title: `跳转至第 ${pg.page} 页 (P${pg.page})`,
          subtitle: pg.summary || `${pg.completed_panels}/${pg.total_panels} 分格 · ${pg.template_id || '漫画页'}`,
          keywords: `p${pg.page} page ${pg.page} 第${pg.page}页 ${pg.summary || ''}`,
          thumbUrl: pg.composed_url || pg.preview_url || undefined,
          badge: pg.page === currentPage ? '当前页' : `P${pg.page}`,
          icon: <Layers className="w-4 h-4 studio-accent-text" />,
          run: () => onSelectPage(pg.page),
        });
      }
    }

    // Direct Project Switcher entries
    for (const proj of projects) {
      base.push({
        id: `proj-${proj.id}`,
        group: '切换工程',
        title: `切换工程：${proj.title}`,
        subtitle: `${proj.pages_count} 页 · ${proj.mode === 'manga2manga' ? '漫画重绘' : '小说漫改'} · ${proj.id}`,
        keywords: `project switch ${proj.title} ${proj.id} 工程 切换`,
        thumbUrl: proj.thumb_url || undefined,
        badge: proj.id === activeProject?.id ? '当前' : `${proj.pages_count}p`,
        icon: <FolderOpen className="w-4 h-4 studio-amber-text" />,
        run: () => onSelectProject(proj.id),
      });
    }

    return base;
  }, [
    activeProject,
    currentPage,
    hasSourcePage,
    onAutoPopulateLiving,
    onOpenAiBridge,
    onOpenCharacterTemplates,
    onOpenExportModal,
    onOpenFilmstripWall,
    onOpenInpaint,
    onOpenLocalization,
    onOpenProjectSettings,
    onOpenReader,
    onOpenShortcuts,
    onOpenWizard,
    onOpenWizardRedraw,
    onReleaseVram,
    onRunPageQa,
    onSelectPage,
    onSelectProject,
    onTogglePinboard,
    onToggleSourceCompare,
    onToggleStudioMode,
    onToggleTheme,
    onToggleWorkspaceMode,
    projects,
    studioMode,
    theme,
    workspaceMode,
  ]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) {
      // Show top studio actions + first 6 pages + up to 5 projects cleanly when empty
      const core = actions.filter((a) => a.group !== '页面直达' && a.group !== '切换工程');
      const pagesSlice = actions.filter((a) => a.group === '页面直达').slice(0, 6);
      const projsSlice = actions.filter((a) => a.group === '切换工程').slice(0, 4);
      return [...core, ...pagesSlice, ...projsSlice];
    }
    const tokens = q.split(/\s+/).filter(Boolean);
    return actions.filter((a) => {
      const hay = `${a.title} ${a.subtitle || ''} ${a.keywords || ''} ${a.group}`.toLowerCase();
      return tokens.every((t) => hay.includes(t));
    });
  }, [actions, query]);

  useEffect(() => {
    setActiveIdx(0);
  }, [query]);

  // Capture-phase keyboard navigation
  useEffect(() => {
    if (!open) return;
    const onKeyCapture = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        e.stopPropagation();
        onClose();
        return;
      }
      if (e.key === 'ArrowDown') {
        e.preventDefault();
        e.stopPropagation();
        setActiveIdx((i) => (filtered.length > 0 ? (i + 1) % filtered.length : 0));
      } else if (e.key === 'ArrowUp') {
        e.preventDefault();
        e.stopPropagation();
        setActiveIdx((i) => (filtered.length > 0 ? (i - 1 + filtered.length) % filtered.length : 0));
      } else if (e.key === 'Enter' && filtered[activeIdx]) {
        e.preventDefault();
        e.stopPropagation();
        const chosen = filtered[activeIdx];
        onClose();
        chosen.run();
      }
    };
    window.addEventListener('keydown', onKeyCapture, true);
    return () => window.removeEventListener('keydown', onKeyCapture, true);
  }, [activeIdx, filtered, onClose, open]);

  // Scroll active item smoothly into view
  useEffect(() => {
    if (!open || !listRef.current) return;
    const el = listRef.current.querySelector('[data-palette-active="true"]') as HTMLElement | null;
    if (el) el.scrollIntoView({ block: 'nearest' });
  }, [activeIdx, open]);

  if (!open) return null;

  // Group filtered items preserving order
  const grouped: { group: string; items: { item: CommandPaletteAction; flatIndex: number }[] }[] = [];
  const map = new Map<string, { item: CommandPaletteAction; flatIndex: number }[]>();
  filtered.forEach((item, flatIndex) => {
    let bucket = map.get(item.group);
    if (!bucket) {
      bucket = [];
      map.set(item.group, bucket);
      grouped.push({ group: item.group, items: bucket });
    }
    bucket.push({ item, flatIndex });
  });

  return (
    <div
      data-testid="command-palette-modal"
      className="fixed inset-0 z-[75] bg-black/60 backdrop-blur-md flex items-start justify-center pt-[10vh] px-4 spatial-modal-backdrop"
      onClick={onClose}
    >
      <div
        className="w-full max-w-2xl rounded-2xl border border-studio-borderStrong overflow-hidden flex flex-col max-h-[76vh] spatial-modal-sheet"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Top Omnibar Search Input */}
        <div className="px-4 h-14 border-b border-studio-border flex items-center gap-3 shrink-0">
          <div className="w-7 h-7 rounded-lg studio-badge-indigo flex items-center justify-center shrink-0">
            <Command className="w-3.5 h-3.5" />
          </div>
          <div className="relative flex-1 flex items-center">
            <Search className="w-4 h-4 text-studio-muted shrink-0 mr-2" />
            <input
              ref={inputRef}
              type="text"
              data-testid="command-palette-input"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="搜索 30+ 空间指令、跳转页面 (如 P12)、或切换漫画工程…"
              className="w-full bg-transparent text-sm text-studio-text placeholder:text-studio-muted outline-none"
            />
          </div>
          {query && (
            <button
              type="button"
              onClick={() => setQuery('')}
              className="text-[11px] text-studio-muted hover:text-studio-text px-1.5 py-0.5 rounded bg-studio-surface"
            >
              清空
            </button>
          )}
          <span className="spatial-kbd shrink-0">ESC</span>
          <button
            type="button"
            data-testid="command-palette-close-btn"
            onClick={onClose}
            className="w-7 h-7 rounded-lg hover:bg-studio-surface flex items-center justify-center text-studio-muted hover:text-studio-text shrink-0"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Fuzzy Action Results */}
        <div ref={listRef} className="flex-1 min-h-0 overflow-y-auto studio-scroll p-2.5 space-y-3">
          {filtered.length === 0 ? (
            <div className="py-12 text-center space-y-1.5 text-xs text-studio-muted">
              <Gauge className="w-7 h-7 mx-auto opacity-45" />
              <div className="font-medium text-studio-text">未找到匹配「{query}」的空间指令</div>
              <p>试试输入：动态漫画、导出、重绘、显存、P1、主题、阅读…</p>
            </div>
          ) : (
            grouped.map((section) => (
              <div key={section.group} className="space-y-1">
                <div className="px-2.5 py-0.5 text-[10.5px] font-semibold tracking-wider text-studio-muted uppercase">
                  {section.group}
                </div>
                <div className="space-y-0.5">
                  {section.items.map(({ item, flatIndex }) => {
                    const isActive = flatIndex === activeIdx;
                    return (
                      <button
                        key={item.id}
                        type="button"
                        data-testid={`command-item-${item.id}`}
                        data-palette-active={isActive ? 'true' : undefined}
                        onMouseEnter={() => setActiveIdx(flatIndex)}
                        onClick={() => {
                          onClose();
                          item.run();
                        }}
                        className={`relative w-full px-3 py-2 rounded-xl text-left flex items-center gap-3 transition-all duration-150 ${
                          isActive
                            ? 'bg-indigo-600/18 border border-indigo-500/55 shadow-sm'
                            : 'border border-transparent hover:bg-studio-surface/80'
                        }`}
                      >
                        {isActive && (
                          <span
                            aria-hidden="true"
                            className="absolute left-0.5 top-1/2 -translate-y-1/2 w-1 h-5 rounded-full bg-indigo-400 shadow-[0_0_10px_rgba(129,140,248,0.9)]"
                          />
                        )}
                        {item.thumbUrl ? (
                          <div className="w-8 h-10 rounded-md overflow-hidden border border-studio-border shrink-0 bg-studio-app">
                            <img src={item.thumbUrl} alt="" className="w-full h-full object-cover" />
                          </div>
                        ) : (
                          <div
                            className={`w-8 h-8 rounded-lg flex items-center justify-center shrink-0 transition ${
                              isActive
                                ? 'bg-indigo-600 text-white shadow-sm'
                                : 'bg-studio-surface border border-studio-border'
                            }`}
                          >
                            {isActive && React.isValidElement(item.icon)
                              ? React.cloneElement(item.icon as React.ReactElement<{ className?: string }>, {
                                  className: 'w-4 h-4 text-white',
                                })
                              : item.icon}
                          </div>
                        )}

                        <div className="min-w-0 flex-1">
                          <div className="flex items-center gap-2">
                            <span className="text-xs font-semibold text-studio-text truncate">
                              {item.title}
                            </span>
                            {item.badge && (
                              <span className="px-1.5 py-0.5 rounded-full studio-badge-indigo text-[9.5px] font-semibold shrink-0">
                                {item.badge}
                              </span>
                            )}
                          </div>
                          {item.subtitle && (
                            <div className="text-[11px] text-studio-muted truncate mt-0.5">
                              {item.subtitle}
                            </div>
                          )}
                        </div>

                        {item.shortcut ? (
                          <span className="spatial-kbd shrink-0">{item.shortcut}</span>
                        ) : isActive ? (
                          <span className="spatial-kbd shrink-0">↵</span>
                        ) : null}
                      </button>
                    );
                  })}
                </div>
              </div>
            ))
          )}
        </div>

        {/* Footer Telemetry Hint Bar */}
        <div className="px-4 py-2 border-t border-studio-border bg-studio-surface/65 flex items-center justify-between text-[10.5px] text-studio-muted shrink-0">
          <div className="flex items-center gap-3">
            <span className="flex items-center gap-1">
              <span className="spatial-kbd">↑</span>
              <span className="spatial-kbd">↓</span>
              <span>选择</span>
            </span>
            <span className="flex items-center gap-1">
              <span className="spatial-kbd">↵</span>
              <span>执行</span>
            </span>
            <span className="flex items-center gap-1">
              <span className="spatial-kbd">ESC</span>
              <span>关闭</span>
            </span>
          </div>
          <div className="flex items-center gap-1.5 font-mono">
            <Stethoscope className="w-3 h-3 studio-accent-text" />
            <span>MangaFlowStudio · 空间指令台</span>
          </div>
        </div>
      </div>
    </div>
  );
};
