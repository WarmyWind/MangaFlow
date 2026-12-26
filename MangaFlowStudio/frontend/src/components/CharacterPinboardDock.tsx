import React, { useEffect, useMemo, useState } from 'react';
import {
  Image as ImageIcon,
  Loader2,
  Maximize2,
  Palette,
  Pin,
  Users,
  X,
} from 'lucide-react';
import { studioApi } from '../api/client';
import { DriftLintBadge } from './DriftLintBadge';
import { lintCharacterDriftLocal } from '../utils/driftLinter';
import type { PageScene, ProjectCharacterConfig, ProjectDetail } from '../types/studio';

interface CharacterPinboardDockProps {
  open: boolean;
  project: ProjectDetail | null;
  scene: PageScene | null;
  refreshToken: number;
  onClose: () => void;
}

export const CharacterPinboardDock: React.FC<CharacterPinboardDockProps> = ({
  open,
  project,
  scene,
  refreshToken,
  onClose,
}) => {
  const [characters, setCharacters] = useState<ProjectCharacterConfig[]>([]);
  const [loading, setLoading] = useState(false);
  const [scope, setScope] = useState<'page' | 'all'>('page');
  const [zoomChar, setZoomChar] = useState<ProjectCharacterConfig | null>(null);
  const loadedProjectIdRef = React.useRef<string | null>(null);

  // Stale-while-revalidate: keep cached characters visible during background refreshes for the same project!
  useEffect(() => {
    if (!open || !project) return;
    let cancelled = false;
    const isNewProject = loadedProjectIdRef.current !== project.id;
    if (isNewProject) {
      setCharacters([]);
    }
    setLoading(true);
    void studioApi
      .getProjectConfig(project.id)
      .then((cfg) => {
        if (!cancelled) {
          loadedProjectIdRef.current = project.id;
          setCharacters(cfg.characters || []);
        }
      })
      .catch(() => {
        if (!cancelled && isNewProject) setCharacters([]);
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [open, project?.id, refreshToken]);

  // Escape closes lightbox FIRST without closing dock!
  useEffect(() => {
    if (!zoomChar) return;
    const onKeyCapture = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        e.stopPropagation();
        setZoomChar(null);
      }
    };
    window.addEventListener('keydown', onKeyCapture, true);
    return () => window.removeEventListener('keydown', onKeyCapture, true);
  }, [zoomChar]);

  const currentPageCharIds = useMemo(() => {
    const ids = new Set<string>();
    for (const pnl of scene?.panels || []) {
      for (const cid of pnl.character_ids || []) {
        if (cid) ids.add(cid);
      }
    }
    return ids;
  }, [scene]);

  const displayedCharacters = useMemo(() => {
    if (scope === 'all' || currentPageCharIds.size === 0) return characters;
    const matched = characters.filter((c) => currentPageCharIds.has(c.id));
    return matched.length > 0 ? matched : characters;
  }, [characters, currentPageCharIds, scope]);

  if (!open) return null;

  return (
    <>
      <aside
        data-testid="character-pinboard-dock"
        className="w-[252px] xl:w-[274px] shrink-0 bg-studio-panel border-r border-studio-border flex flex-col min-h-0 z-20"
      >
        {/* Header */}
        <div className="h-10 px-3 border-b border-studio-border flex items-center justify-between gap-2 shrink-0">
          <div className="flex items-center gap-1.5 min-w-0">
            <Pin className="w-3.5 h-3.5 studio-accent-text shrink-0" />
            <span className="text-xs font-semibold text-studio-text truncate">人设对照板 (R)</span>
            {loading && characters.length > 0 && (
              <Loader2 className="w-3 h-3 animate-spin text-studio-muted shrink-0" />
            )}
          </div>
          <button
            type="button"
            data-testid="pinboard-close-btn"
            onClick={onClose}
            title="收起人设对照板 (R)"
            className="w-6 h-6 rounded-md hover:bg-studio-surface flex items-center justify-center text-studio-muted hover:text-studio-text"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>

        {/* Scope Toggle */}
        <div className="px-2.5 py-2 border-b border-studio-border bg-studio-surface/45 shrink-0">
          <div className="grid grid-cols-2 gap-1 bg-studio-panel p-0.5 rounded-lg border border-studio-border">
            <button
              type="button"
              data-testid="pinboard-scope-page"
              onClick={() => setScope('page')}
              className={`h-6 rounded text-[11px] font-medium transition ${
                scope === 'page'
                  ? 'bg-indigo-600 text-white shadow-sm'
                  : 'text-studio-secondary hover:text-studio-text'
              }`}
            >
              本页出场 ({currentPageCharIds.size > 0 ? currentPageCharIds.size : characters.length})
            </button>
            <button
              type="button"
              data-testid="pinboard-scope-all"
              onClick={() => setScope('all')}
              className={`h-6 rounded text-[11px] font-medium transition ${
                scope === 'all'
                  ? 'bg-indigo-600 text-white shadow-sm'
                  : 'text-studio-secondary hover:text-studio-text'
              }`}
            >
              全部角色 ({characters.length})
            </button>
          </div>
        </div>

        {/* Scrollable Character Reference Cards */}
        <div className="flex-1 min-h-0 overflow-y-auto studio-scroll p-2.5 space-y-2.5">
          {loading && characters.length === 0 ? (
            <div className="py-10 flex items-center justify-center gap-2 text-xs text-studio-muted">
              <Loader2 className="w-4 h-4 animate-spin studio-accent-text" />
              <span>加载人设对照板…</span>
            </div>
          ) : displayedCharacters.length === 0 ? (
            <div className="py-10 px-3 text-center space-y-1.5 text-xs text-studio-muted">
              <Users className="w-6 h-6 mx-auto opacity-45" />
              <div className="font-medium text-studio-secondary">暂无角色设定图</div>
              <p className="text-[11px] leading-relaxed">
                前往「5步引导 → 角色抗漂移」或「项目设定」提取角色并绘制三视图后，即可在此随时对照画质细节。
              </p>
            </div>
          ) : (
            displayedCharacters.map((ch) => {
              const driftWarnings = lintCharacterDriftLocal(ch);
              return (
                <div
                  key={ch.id}
                  data-testid={`pinboard-char-card-${ch.id}`}
                  className="rounded-xl bg-studio-surface border border-studio-border overflow-hidden space-y-2 p-2.5"
                >
                  {/* Uncropped 3:2 Reference Image (Click to Zoom!) */}
                  <button
                    type="button"
                    data-testid={`pinboard-zoom-btn-${ch.id}`}
                    disabled={!ch.ref_url}
                    onClick={() => ch.ref_url && setZoomChar(ch)}
                    className={`w-full aspect-[3/2] rounded-lg border border-studio-border overflow-hidden relative flex items-center justify-center group ${
                      ch.ref_url ? 'bg-white cursor-zoom-in' : 'bg-studio-app cursor-default'
                    }`}
                  >
                    {ch.ref_url ? (
                      <>
                        <img
                          src={ch.ref_url}
                          alt={ch.name}
                          className="w-full h-full object-contain"
                        />
                        <span className="absolute top-1.5 right-1.5 opacity-0 group-hover:opacity-100 transition px-1.5 py-0.5 rounded bg-black/70 text-white text-[9.5px] font-medium flex items-center gap-0.5 backdrop-blur-sm">
                          <Maximize2 className="w-2.5 h-2.5" />
                          <span>放大三视图</span>
                        </span>
                      </>
                    ) : (
                      <div className="flex flex-col items-center gap-1 text-studio-muted">
                        <ImageIcon className="w-5 h-5 opacity-45" />
                        <span className="text-[10px]">未绘制参考三视图</span>
                      </div>
                    )}
                  </button>

                  {/* Character Header + Drift Chip */}
                  <div className="space-y-1">
                    <div className="flex items-center justify-between gap-1.5">
                      <span className="text-xs font-semibold text-studio-text truncate">{ch.name}</span>
                      <DriftLintBadge
                        warnings={driftWarnings}
                        characterId={ch.id}
                        compact
                        showCleanBadge={false}
                      />
                    </div>
                    {(ch.age_appearance || ch.role_summary) && (
                      <p className="text-[10.5px] text-studio-muted line-clamp-2 leading-snug">
                        {[ch.age_appearance, ch.role_summary].filter(Boolean).join(' · ')}
                      </p>
                    )}
                  </div>

                  {/* Key Visual Anchors & Palette */}
                  <div className="space-y-1 text-[10.5px] pt-1 border-t border-studio-border/70">
                    {ch.slots?.canonical_palette && (
                      <div className="flex items-start gap-1 text-studio-secondary">
                        <Palette className="w-3 h-3 studio-accent-text shrink-0 mt-0.5" />
                        <span className="leading-snug">{ch.slots.canonical_palette}</span>
                      </div>
                    )}
                    {ch.slots?.signature_anchor && (
                      <div className="rounded-md bg-studio-panel border border-studio-border px-2 py-1 text-studio-text leading-snug">
                        <span className="text-[9.5px] font-semibold studio-accent-text mr-1">锚点:</span>
                        {ch.slots.signature_anchor}
                      </div>
                    )}
                    {ch.slots?.head && (
                      <div className="text-studio-muted leading-snug line-clamp-2">
                        <span className="font-medium text-studio-secondary">发型/瞳色：</span>
                        {ch.slots.head}
                      </div>
                    )}
                    {ch.slots?.upper && (
                      <div className="text-studio-muted leading-snug line-clamp-2">
                        <span className="font-medium text-studio-secondary">服装：</span>
                        {ch.slots.upper}
                      </div>
                    )}
                  </div>
                </div>
              );
            })
          )}
        </div>
      </aside>

      {/* Full-Size 3-View Turnaround Zoom Lightbox */}
      {zoomChar && zoomChar.ref_url && (
        <div
          data-testid="pinboard-zoom-lightbox"
          className="fixed inset-0 z-[70] bg-black/80 backdrop-blur-sm flex items-center justify-center p-5"
          onClick={() => setZoomChar(null)}
        >
          <div
            className="w-full max-w-5xl max-h-[90vh] rounded-2xl bg-studio-panel border border-studio-borderStrong shadow-2xl overflow-hidden flex flex-col"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="px-4 py-3 border-b border-studio-border flex items-center justify-between gap-3">
              <div className="min-w-0">
                <div className="text-sm font-semibold text-studio-text truncate">
                  角色三视图对照 · {zoomChar.name}
                </div>
                <div className="text-[11px] text-studio-secondary truncate mt-0.5">
                  {[zoomChar.slots?.canonical_palette, zoomChar.slots?.signature_anchor]
                    .filter(Boolean)
                    .join(' · ')}
                </div>
              </div>
              <button
                type="button"
                data-testid="pinboard-zoom-close-btn"
                onClick={() => setZoomChar(null)}
                className="w-8 h-8 rounded-lg hover:bg-studio-surface flex items-center justify-center text-studio-muted hover:text-studio-text"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <div className="flex-1 min-h-0 p-4 bg-white flex items-center justify-center overflow-auto">
              <img
                src={zoomChar.ref_url}
                alt={zoomChar.name}
                className="max-w-full max-h-[76vh] object-contain"
              />
            </div>
          </div>
        </div>
      )}
    </>
  );
};
