import { pageMapping } from '../utils/formatters';
import React, { useState } from 'react';
import { BookOpen, FastForward, Image as ImageIcon, MapPin, RefreshCw, Settings2, Users, X } from 'lucide-react';
import { LiquidTabs } from './LiquidTabs';
import type { ProjectDetail } from '../types/studio';

interface LeftPagesDrawerProps {
  open: boolean;
  project: ProjectDetail | null;
  currentPage: number;
  onSelectPage: (page: number) => void;
  onContinuePages: () => void;
  onRegeneratePage: (page: number) => void;
  onOpenProjectSettings: () => void;
  onClose: () => void;
}

const TIME_OF_DAY_ZH: Record<string, string> = {
  night: '夜晚',
  midnight: '深夜',
  afternoon: '午后',
  morning: '清晨',
  dawn: '黎明',
  evening: '傍晚',
  dusk: '黄昏',
  sunset: '日落',
  day: '白昼',
  noon: '正午',
  daytime: '日间',
};

function localizeTimeOfDay(raw: string): string {
  if (!raw) return '';
  const key = raw.trim().toLowerCase();
  return TIME_OF_DAY_ZH[key] || raw;
}

export const LeftPagesDrawer: React.FC<LeftPagesDrawerProps> = ({
  open,
  project,
  currentPage,
  onSelectPage,
  onContinuePages,
  onRegeneratePage,
  onOpenProjectSettings,
  onClose,
}) => {
  const [tab, setTab] = useState<'pages' | 'bible'>('pages');

  if (!open) return null;

  return (
    <>
      {/* Subtle click-outside backdrop on compact screens (< 1280px) */}
      <div
        onClick={onClose}
        className="xl:hidden fixed inset-0 top-[48px] left-12 bg-black/35 z-20"
      />
      <aside
        data-testid="left-pages-drawer"
        className="w-64 shrink-0 spatial-glass border-r border-studio-border flex flex-col min-h-0 max-xl:fixed max-xl:left-12 max-xl:top-[48px] max-xl:bottom-0 max-xl:z-30 max-xl:shadow-float xl:relative xl:z-10"
      >
        <div className="h-10 px-3 border-b border-studio-border flex items-center justify-between shrink-0">
          <LiquidTabs<'pages' | 'bible'>
            value={tab}
            onChange={setTab}
            buttonClassName="px-2 py-1 text-[11.5px] font-medium"
            options={[
              { id: 'pages', testId: 'left-drawer-tab-pages', label: `页面 (${project?.pages.length ?? 0})` },
              { id: 'bible', testId: 'left-drawer-tab-bible', label: '角色设定' },
            ]}
          />
          <button
            type="button"
            onClick={onClose}
            className="w-6 h-6 rounded hover:bg-studio-surface flex items-center justify-center text-studio-muted hover:text-studio-text"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>

        <div className="flex-1 min-h-0 overflow-y-auto studio-scroll p-2.5 space-y-2.5">
          {!project ? (
            <div className="py-12 text-center text-xs text-studio-muted">请先在顶部选择一个漫画工程</div>
          ) : tab === 'pages' ? (
            <>
              <button
                type="button"
                onClick={onContinuePages}
                className="w-full h-8 rounded-lg studio-soft-indigo-btn text-xs font-medium flex items-center justify-center gap-1.5 transition"
              >
                <FastForward className="w-3.5 h-3.5" />
                <span>沿用配置 · 续写下几页</span>
              </button>
              {project.pages.map((pg) => {
                const active = pg.page === currentPage;
                const mapping = pageMapping(pg.page, pg);
                const allDone = pg.completed_panels === pg.total_panels && pg.total_panels > 0;
                return (
                  <div
                    key={pg.page}
                    data-glow-card=""
                    className={`w-full rounded-xl p-2 border text-left transition ${
                      active
                        ? 'studio-badge-indigo ring-1 ring-indigo-500/35 shadow-sm'
                        : 'bg-studio-surface/70 hover:bg-studio-surface border-studio-border'
                    }`}
                  >
                    <button
                      type="button"
                      onClick={() => onSelectPage(pg.page)}
                      className="w-full text-left"
                    >
                      <div className="aspect-[210/297] w-full rounded bg-white overflow-hidden border border-black/15 mb-2 flex items-center justify-center">
                        {pg.preview_url ? (
                          <img
                            src={pg.preview_url}
                            alt={`Page ${pg.page}`}
                            loading="lazy"
                            className="w-full h-full object-contain"
                          />
                        ) : (
                          <ImageIcon className="w-6 h-6 text-slate-400" />
                        )}
                      </div>
                      {mapping && (
                        <span data-testid={`page-origin-${pg.page}`} className="block text-[12px] font-semibold studio-accent-text leading-5 break-words mb-1">
                          {mapping.label}
                        </span>
                      )}
                    </button>
                    <div className="flex items-center justify-between text-[11.5px] gap-1">
                      <span className="font-semibold text-studio-text">第 {pg.page} 页</span>
                      <div className="flex items-center gap-1">
                        <span
                          className={`font-mono text-[10px] px-1.5 py-0.5 rounded ${
                            allDone ? 'studio-badge-emerald' : 'studio-badge-amber'
                          }`}
                        >
                          {pg.completed_panels}/{pg.total_panels}格
                        </span>
                        <button
                          type="button"
                          title={`单独重新生成第 ${pg.page} 页`}
                          onClick={() => onRegeneratePage(pg.page)}
                          className="w-6 h-6 rounded hover:bg-studio-panel flex items-center justify-center text-studio-muted hover:text-studio-text"
                        >
                          <RefreshCw className="w-3 h-3" />
                        </button>
                      </div>
                    </div>
                    {pg.summary && (
                      <p className="text-[10.5px] text-studio-muted line-clamp-2 mt-1 leading-relaxed">
                        {pg.summary}
                      </p>
                    )}
                  </div>
                );
              })}
            </>
          ) : (
            <div className="space-y-4">
              <button
                type="button"
                onClick={onOpenProjectSettings}
                className="w-full h-8 rounded-lg studio-soft-indigo-btn text-xs font-medium flex items-center justify-center gap-1.5 transition"
              >
                <Settings2 className="w-3.5 h-3.5" />
                <span>编辑项目人设与全局配置</span>
              </button>
              <div>
                <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-studio-muted mb-2">
                  <Users className="w-3.5 h-3.5" />
                  <span>角色视觉圣经 ({project.characters.length})</span>
                </div>
                {project.characters.length === 0 ? (
                  <div className="text-xs text-studio-muted py-3">暂无角色设定</div>
                ) : (
                  <div className="space-y-2">
                    {project.characters.map((ch) => (
                      <div
                        key={ch.id}
                        className="rounded-lg bg-studio-surface border border-studio-border p-2 flex gap-2.5"
                      >
                        <div className="w-12 h-14 rounded bg-studio-app border border-studio-border overflow-hidden shrink-0 flex items-center justify-center">
                          {ch.ref_url ? (
                            <img src={ch.ref_url} alt={ch.name} className="w-full h-full object-cover" />
                          ) : (
                            <ImageIcon className="w-4 h-4 text-studio-muted" />
                          )}
                        </div>
                        <div className="min-w-0 flex-1">
                          <div className="text-xs font-semibold text-studio-text truncate">{ch.name}</div>
                          <p className="text-[10.5px] text-studio-muted line-clamp-2 mt-0.5">{ch.role_summary}</p>
                          {ch.lora_name && (
                            <div className="mt-1 text-[10px] font-mono studio-accent-text truncate">
                              LoRA · {ch.lora_strength.toFixed(2)}
                            </div>
                          )}
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              <div>
                <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-studio-muted mb-2">
                  <MapPin className="w-3.5 h-3.5" />
                  <span>场景参考 ({project.locations.length})</span>
                </div>
                {project.locations.length === 0 ? (
                  <div className="text-xs text-studio-muted py-3">暂无场景设定</div>
                ) : (
                  <div className="space-y-2">
                    {project.locations.map((loc) => (
                      <div key={loc.id} className="rounded-lg bg-studio-surface border border-studio-border p-2">
                        {loc.ref_url ? (
                          <div className="aspect-video rounded overflow-hidden border border-studio-border mb-1.5">
                            <img src={loc.ref_url} alt={loc.name} className="w-full h-full object-cover" />
                          </div>
                        ) : (
                          <div className="aspect-video rounded bg-studio-app border border-studio-border mb-1.5 flex items-center justify-center">
                            <ImageIcon className="w-4 h-4 text-studio-muted" />
                          </div>
                        )}
                        <div className="flex items-center justify-between gap-2">
                          <span className="text-xs font-medium text-studio-text truncate">{loc.name}</span>
                          {loc.time_of_day && (
                            <span className="text-[10px] px-1.5 py-0.5 rounded studio-badge-neutral shrink-0">
                              {localizeTimeOfDay(loc.time_of_day)}
                            </span>
                          )}
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              {project.pdf_url && (
                <a
                  href={project.pdf_url}
                  target="_blank"
                  rel="noreferrer"
                  className="w-full h-8 rounded-lg studio-soft-indigo-btn text-xs font-medium flex items-center justify-center gap-1.5 transition"
                >
                  <BookOpen className="w-3.5 h-3.5" />
                  <span>打开导出 PDF</span>
                </a>
              )}
            </div>
          )}
        </div>
      </aside>
    </>
  );
};
