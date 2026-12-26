import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { confirmLanguageUse, languageReview } from '../utils/languageQuality';
import {
  CheckCircle2,
  Globe2,
  Languages,
  Loader2,
  RefreshCw,
  Save,
  Sparkles,
  X,
} from 'lucide-react';
import { studioApi } from '../api/client';
import type {
  LocalizationLangCode,
  LocalizationStatusResponse,
  ProjectDetail,
} from '../types/studio';

export const LANG_META_FALLBACK: {
  code: LocalizationLangCode;
  short: string;
  label: string;
  native: string;
  orientHint: string;
}[] = [
  { code: 'zh', short: '中', label: '中文原版', native: '简体中文', orientHint: '竖排' },
  { code: 'en', short: 'EN', label: '英语出海', native: 'English', orientHint: '横排' },
  { code: 'ja', short: '日', label: '日文发行', native: '日本語', orientHint: '竖排' },
  { code: 'ko', short: '한', label: '韩文条漫', native: '한국어', orientHint: '横排' },
];

interface LocalizationModalProps {
  open: boolean;
  project: ProjectDetail | null;
  currentPage: number;
  initialTargetLang?: LocalizationLangCode;
  onLanguageChanged: (activeLanguage: string, availableLanguages?: string[]) => Promise<void> | void;
  onClose: () => void;
  onToast: (msg: string, kind?: 'info' | 'success' | 'error') => void;
}

export const LocalizationModal: React.FC<LocalizationModalProps> = ({
  open,
  project,
  currentPage,
  initialTargetLang = 'en',
  onLanguageChanged,
  onClose,
  onToast,
}) => {
  const [status, setStatus] = useState<LocalizationStatusResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [targetLang, setTargetLang] = useState<LocalizationLangCode>(initialTargetLang);
  const [scope, setScope] = useState<'page' | 'all'>('page');
  const [filterPage, setFilterPage] = useState<number | 'all'>(currentPage || 1);
  const [drafts, setDrafts] = useState<Record<string, string>>({});
  const [busyAction, setBusyAction] = useState<string>('');
  const requestId = useRef(0);

  const projectId = project?.id || null;

  const loadStatus = useCallback(async () => {
    if (!projectId) return;
    const request = ++requestId.current;
    setLoading(true);
    try {
      const res = await studioApi.getProjectLocalization(projectId);
      if (request === requestId.current) setStatus(res);
      return res;
    } catch (e) {
      if (request !== requestId.current) return;
      setStatus(null);
      onToast(`读取多语翻译状态失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
    } finally {
      if (request === requestId.current) setLoading(false);
    }
  }, [onToast, projectId]);

  useEffect(() => {
    if (!open || !projectId) return;
    setTargetLang(initialTargetLang === 'zh' ? 'en' : initialTargetLang);
    setFilterPage(currentPage || 1);
    setDrafts({});
    setStatus(null);
    void loadStatus();
    return () => { requestId.current++; };
    // Only reset draft state when modal opens or project changes — NOT when parent project metadata refreshes!
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open, projectId]);

  // Capture-phase Escape dismissal
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        e.stopPropagation();
        onClose();
      }
    };
    window.addEventListener('keydown', onKey, true);
    return () => window.removeEventListener('keydown', onKey, true);
  }, [open, onClose]);

  const visiblePages = useMemo(() => {
    const pages = status?.pages || [];
    if (filterPage === 'all') return pages;
    return pages.filter((p) => p.page === filterPage);
  }, [filterPage, status]);

  if (!open || !project) return null;

  const activeLang = (status?.active_language || project.active_language || 'zh') as LocalizationLangCode;
  const availableLangs = status?.available_languages || project.available_languages || ['zh'];
  const coverage = status?.language_coverage || {};
  const review = languageReview(status, targetLang);
  const liveReview = languageReview(status, activeLang);
  const riskTracks = [...new Set([targetLang, activeLang])].map((code) => ({
    code, ...languageReview(status, code),
  })).filter((track) => track.fallback || track.warnings.length);

  const handleRunTranslate = async () => {
    if (!window.confirm(`将生成并预览 ${targetLang.toUpperCase()} 译文，可能包含尚未校对的离线草稿。中文原稿会保留，是否继续？`)) return;
    setBusyAction('translate');
    try {
      const pagesArg = scope === 'page' ? [currentPage || 1] : undefined;
      const res = await studioApi.localizeProjectPages(project.id, {
        target_lang: targetLang,
        pages: pagesArg,
        use_llm: true,
        activate: true,
        recompose: true,
      });
      const [fresh] = await Promise.all([
        loadStatus(),
        onLanguageChanged(res.active_language, res.available_languages),
      ]);
      const next = languageReview(fresh ?? null, targetLang);
      const modeZh = next.fallback || res.translator_mode !== 'llm' ? '含离线草稿' : 'AI 翻译';
      onToast(
        `${targetLang.toUpperCase()} 预览 · ${modeZh} · 已校对 ${next.verified}/${next.total}${next.ready ? '' : '，请复核后再发布'}`,
        next.ready ? 'success' : 'info',
      );
    } catch (e) {
      onToast(`多语翻译失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
    } finally {
      setBusyAction('');
    }
  };

  const handleSwitchActiveLanguage = async (lang: LocalizationLangCode) => {
    if (!await confirmLanguageUse(project.id, lang, '预览', status)) return;
    setBusyAction(`switch:${lang}`);
    try {
      const res = await studioApi.setProjectLanguage(project.id, lang, true);
      await loadStatus();
      await onLanguageChanged(res.active_language, res.available_languages);
      const meta = LANG_META_FALLBACK.find((m) => m.code === lang);
      if (lang !== 'zh') setTargetLang(lang);
      onToast(`已切换至「${meta?.label || lang}」预览，中文原稿已保留`, 'info');
    } catch (e) {
      onToast(`切换语言失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
    } finally {
      setBusyAction('');
    }
  };

  const handleSaveInlineTranslation = async (pageNum: number, bubbleId: string, lang: string, value: string) => {
    if (busyAction || !value.trim()) return;
    const key = `${pageNum}:${bubbleId}:${lang}`;
    setBusyAction(`save:${key}`);
    try {
      await studioApi.updateBubbleTranslation(project.id, pageNum, bubbleId, {
        language: lang,
        text: value,
        recompose: true,
      });
      await loadStatus();
      setDrafts((prev) => {
        const next = { ...prev };
        delete next[key];
        return next;
      });
      await onLanguageChanged(status?.active_language || lang, status?.available_languages);
      onToast(`已保存 P${pageNum} 翻译精修并实时更新画布`, 'success');
    } catch (e) {
      onToast(`保存译文失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
    } finally {
      setBusyAction('');
    }
  };

  return (
    <div
      data-testid="localization-modal"
      className="fixed inset-0 z-50 spatial-modal-backdrop flex items-center justify-center p-4"
      onClick={onClose}
    >
      <div
        className="w-full max-w-5xl h-[88vh] rounded-2xl spatial-modal-sheet bg-studio-panel border border-studio-borderStrong flex flex-col overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="h-14 px-5 border-b border-studio-border flex items-center justify-between gap-3 shrink-0">
          <div className="flex items-center gap-2.5 min-w-0">
            <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-sky-500 to-indigo-600 flex items-center justify-center shadow-sm shrink-0">
              <Globe2 className="w-4 h-4 text-white" />
            </div>
            <div className="min-w-0">
              <div className="flex items-center gap-2">
                <h2 className="text-sm font-semibold text-studio-text truncate">
                  一键多语出海中心 · {project.title}
                </h2>
                <span className="px-2 py-0.5 rounded-full studio-badge-indigo text-[10.5px] font-semibold shrink-0">
                  当前画布：{LANG_META_FALLBACK.find((m) => m.code === activeLang)?.label || activeLang}
                </span>
              </div>
              <p className="text-[11px] text-studio-muted truncate">
                无损保留中文原版气泡，一键翻译并自动切换横竖排 + 避脸重排，支持逐句精修与多语版 PDF / 条漫 / CBZ 导出
              </p>
            </div>
          </div>

          <button
            type="button"
            data-testid="localization-close-btn"
            onClick={onClose}
            className="w-8 h-8 rounded-lg hover:bg-studio-surface flex items-center justify-center text-studio-muted hover:text-studio-text shrink-0"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Top Controls: Target Language + Scope + Auto-Translate CTA + Instant Track Switcher */}
        <div className="px-5 py-3 border-b border-studio-border bg-studio-surface/55 space-y-2.5 shrink-0 max-h-[45vh] overflow-y-auto studio-scroll">
          <div className="flex items-center justify-between gap-3 flex-wrap">
            {/* Target Language Picker */}
            <div className="flex items-center gap-1.5 flex-wrap">
              <span className="text-[11px] font-semibold text-studio-secondary flex items-center gap-1 mr-1">
                <Languages className="w-3.5 h-3.5 studio-accent-text" />
                <span>编辑 / 翻译语言：</span>
              </span>
              {LANG_META_FALLBACK.map((lang) => {
                const isTarget = targetLang === lang.code;
                const isLive = activeLang === lang.code;
                const track = languageReview(status, lang.code);
                return (
                  <button
                    key={lang.code}
                    type="button"
                    data-testid={`loc-target-${lang.code}`}
                    onClick={() => setTargetLang(lang.code)}
                    aria-pressed={isTarget}
                    disabled={Boolean(busyAction)}
                    className={`min-h-[48px] px-2.5 py-1 rounded-lg border text-[12px] font-medium flex items-center gap-1.5 transition ${
                      isTarget
                        ? 'bg-indigo-600 border-indigo-500 text-white shadow-sm'
                        : 'bg-studio-panel hover:bg-studio-hover border-studio-border text-studio-text'
                    }`}
                  >
                    <span className="font-bold">{lang.short}</span>
                    <span className="text-left leading-[17px] tabular-nums">
                      <span className="block">已填充 {track.filled}/{track.total}</span>
                      <span className="block">已校对 {track.known ? `${track.verified}/${track.total}` : '待确认'}</span>
                    </span>
                    {isLive && <span className="text-[11px]">画布</span>}
                  </button>
                );
              })}
            </div>

            {/* Scope + Auto-Translate Trigger */}
            <div className="flex items-center gap-2">
              <div className="flex items-center bg-studio-panel p-0.5 rounded-lg border border-studio-border text-[11px]">
                <button
                  type="button"
                  data-testid="loc-scope-page"
                  onClick={() => setScope('page')}
                  className={`h-7 px-2 rounded-md font-medium transition ${
                    scope === 'page' ? 'bg-indigo-600 text-white' : 'text-studio-secondary hover:text-studio-text'
                  }`}
                >
                  当前页 (P{currentPage})
                </button>
                <button
                  type="button"
                  data-testid="loc-scope-all"
                  onClick={() => setScope('all')}
                  className={`h-7 px-2 rounded-md font-medium transition ${
                    scope === 'all' ? 'bg-indigo-600 text-white' : 'text-studio-secondary hover:text-studio-text'
                  }`}
                >
                  全书 ({project.pages.length} 页)
                </button>
              </div>

              {targetLang !== 'zh' && (
                <button
                  type="button"
                  data-testid="loc-run-translate-btn"
                  disabled={Boolean(busyAction) || loading}
                  onClick={() => void handleRunTranslate()}
                  className="h-8 px-3.5 rounded-lg bg-gradient-to-r from-indigo-600 to-violet-600 hover:from-indigo-500 hover:to-violet-500 text-white text-xs font-semibold flex items-center gap-1.5 shadow-sm disabled:opacity-50 whitespace-nowrap transition"
                >
                  {busyAction === 'translate' ? (
                    <Loader2 className="w-3.5 h-3.5 animate-spin" />
                  ) : (
                    <Sparkles className="w-3.5 h-3.5" />
                  )}
                  <span>
                    {busyAction === 'translate'
                      ? '正在翻译并避脸重排…'
                      : `一键翻译为 ${targetLang.toUpperCase()} 并预览`}
                  </span>
                </button>
              )}
            </div>
          </div>

          {status && (
            <div data-testid="loc-quality" aria-live="polite" className="flex flex-wrap items-center gap-2 text-[13px]">
              <strong className="text-studio-text">{targetLang.toUpperCase()} · 全书</strong>
              <span>已填充 {review.filled}/{review.total}</span>
              <span>已校对 {review.known ? `${review.verified}/${review.total}` : '待确认'}</span>
              <span className={`px-2 rounded ${review.ready ? 'studio-badge-emerald' : 'studio-badge-amber'}`}>
                {review.ready ? '校对完成' : '待校对'}
              </span>
            </div>
          )}
          {riskTracks.map((track) => (
            <div key={track.code} data-testid={`loc-risk-${track.code}`} role="status"
              className="rounded-lg studio-badge-amber px-3 py-2 text-[13px] leading-5">
              <strong>{track.code.toUpperCase()} · {track.fallback ? '含离线草稿，请人工校对' : '译文待复核'}</strong>
              <ul className="list-disc pl-5">
                {track.warnings.map((reason) => <li key={reason}>{reason}</li>)}
              </ul>
            </div>
          ))}

          {/* Instant Lossless Active Track Switcher + Page Filter */}
          <div className="flex items-center justify-between gap-2 flex-wrap pt-1 border-t border-studio-border/60">
            <div className="flex items-center gap-1.5 flex-wrap">
              <span className="text-[12px] text-studio-secondary">画布预览</span>
              {LANG_META_FALLBACK.map((lang) => {
                const isLive = activeLang === lang.code;
                const hasTrack = availableLangs.includes(lang.code) || (coverage[lang.code] || 0) > 0;
                return (
                  <button
                    key={lang.code}
                    type="button"
                    data-testid={`loc-switch-active-${lang.code}`}
                    aria-pressed={isLive}
                    disabled={Boolean(busyAction) || (!hasTrack && lang.code !== 'zh')}
                    onClick={() => void handleSwitchActiveLanguage(lang.code)}
                    className={`h-8 px-2 rounded-full text-[12px] font-semibold flex items-center gap-1 transition disabled:opacity-40 ${
                      isLive
                        ? 'studio-badge-emerald'
                        : 'bg-studio-panel hover:bg-studio-hover border border-studio-border text-studio-secondary hover:text-studio-text'
                    }`}
                  >
                    <span>{lang.code === 'zh' && !isLive ? '切回中文原稿' : `${lang.short} · ${lang.label}`}</span>
                    {isLive && <span>{lang.code !== 'zh' && !liveReview.ready ? '草稿预览中' : '预览中'}</span>}
                  </button>
                );
              })}
            </div>

            <div className="flex items-center gap-1.5">
              <select
                data-testid="loc-page-filter"
                value={filterPage === 'all' ? 'all' : String(filterPage)}
                onChange={(e) => setFilterPage(e.target.value === 'all' ? 'all' : Number(e.target.value))}
                className="studio-select h-7 px-2 text-[11px]"
              >
                <option value="all">显示全部页面 ({project.pages.length} 页)</option>
                {project.pages.map((p) => (
                  <option key={p.page} value={String(p.page)}>
                    仅第 {p.page} 页
                  </option>
                ))}
              </select>
              <button
                type="button"
                disabled={loading}
                onClick={() => void loadStatus()}
                title="刷新翻译表"
                className="w-7 h-7 rounded-md bg-studio-panel hover:bg-studio-hover border border-studio-border flex items-center justify-center text-studio-secondary hover:text-studio-text"
              >
                <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
              </button>
            </div>
          </div>
        </div>

        {/* Side-by-Side Original vs Translated Inline Editable Table */}
        <div className="flex-1 min-h-0 overflow-y-auto studio-scroll p-4 space-y-4">
          {loading && !status ? (
            <div className="py-16 flex items-center justify-center gap-2 text-xs text-studio-muted">
              <Loader2 className="w-4 h-4 animate-spin studio-accent-text" />
              <span>正在加载全书台词与多语翻译对照表…</span>
            </div>
          ) : visiblePages.length === 0 || visiblePages.every((p) => p.bubbles.length === 0) ? (
            <div className="py-16 text-center space-y-1.5 text-xs text-studio-muted">
              <Globe2 className="w-8 h-8 mx-auto opacity-45" />
              <div className="font-medium text-studio-text">所选页面暂无对白气泡</div>
              <p>可在画布添加对白气泡后，再一键翻译为多国语言。</p>
            </div>
          ) : (
            visiblePages.map((pg) => {
              if (pg.bubbles.length === 0) return null;
              return (
                <div
                  key={pg.page}
                  className="rounded-xl border border-studio-border bg-studio-surface/65 overflow-hidden"
                >
                  <div className="px-3.5 py-2 border-b border-studio-border bg-studio-panel/80 flex items-center justify-between text-xs">
                    <span className="font-semibold text-studio-text font-mono">
                      第 {pg.page} 页 · {pg.bubbles.length} 条气泡
                    </span>
                    <span className="text-[10.5px] text-studio-muted">
                      右侧修改后点「保存」即时同步画布与导出
                    </span>
                  </div>

                  <div className="divide-y divide-studio-border/70">
                    {pg.bubbles.map((b) => {
                      const origZh = b.translations?.zh || b.text || '';
                      const savedTarget = b.translations?.[targetLang] ?? (targetLang === activeLang ? b.text : '');
                      const draftKey = `${pg.page}:${b.id}:${targetLang}`;
                      const curVal = draftKey in drafts ? drafts[draftKey] : savedTarget;
                      const isDirty = draftKey in drafts && drafts[draftKey] !== savedTarget;
                      const isSaving = busyAction === `save:${draftKey}`;
                      const quality = b.translation_quality?.[targetLang] ?? (targetLang === activeLang ? b : undefined);
                      const source = quality?.translation_source;
                      const sourceLabel = !savedTarget ? '未填充' : source === 'manual' ? '人工校对'
                        : source === 'llm' ? 'AI 翻译' : source === 'offline_fallback' ? '离线草稿' : '来源待核';
                      const needsReview = isDirty || !savedTarget || quality?.needs_review !== false;

                      return (
                        <div
                          key={b.id}
                          data-testid={`loc-row-${b.id}`}
                          className="p-3 grid grid-cols-1 md:grid-cols-12 gap-2.5 items-start"
                        >
                          <div className="md:col-span-5 space-y-1">
                            <div className="flex items-center flex-wrap gap-1.5 text-[12px]">
                              <span className="px-1.5 py-0.5 rounded bg-studio-panel border border-studio-border font-mono text-studio-muted">
                                {b.panel_id || `P${pg.page}`}
                              </span>
                              <span className="px-1.5 py-0.5 rounded studio-badge-neutral font-medium">
                                {b.kind}
                              </span>
                              <span className="text-studio-secondary">{sourceLabel}</span>
                              {needsReview && <span className="studio-badge-amber px-1.5 rounded">待审</span>}
                              {b.speaker && (
                                <span className="font-semibold text-studio-text truncate">{b.speaker}</span>
                              )}
                            </div>
                            <div className="rounded-lg bg-studio-panel/75 border border-studio-border px-2.5 py-1.5 text-xs text-studio-secondary leading-relaxed">
                              {origZh || '（空台词）'}
                            </div>
                            {quality?.warnings?.map((reason) => (
                              <div key={reason} className="studio-amber-text text-[12px]">{reason}</div>
                            ))}
                          </div>

                          <div className="md:col-span-7 flex items-start gap-2">
                            <textarea
                              rows={2}
                              data-testid={`loc-input-${b.id}`}
                              value={curVal}
                              aria-label={`${b.id} · ${targetLang.toUpperCase()} 译文`}
                              disabled={Boolean(busyAction)}
                              onChange={(e) =>
                                setDrafts((prev) => ({ ...prev, [draftKey]: e.target.value }))
                              }
                              onKeyDown={(e) => {
                                if ((e.ctrlKey || e.metaKey) && e.key === 'Enter' && curVal.trim()) {
                                  e.preventDefault();
                                  void handleSaveInlineTranslation(pg.page, b.id, targetLang, curVal);
                                }
                              }}
                              placeholder={`输入或点击上方一键生成 ${targetLang.toUpperCase()} 译文…`}
                              className="studio-input min-w-0 flex-1 p-2 text-[13px] leading-relaxed resize-y"
                            />
                            <button
                              type="button"
                              data-testid={`loc-save-${b.id}`}
                              disabled={Boolean(busyAction) || !curVal.trim() || !needsReview}
                              onClick={() =>
                                void handleSaveInlineTranslation(pg.page, b.id, targetLang, curVal)
                              }
                              className={`h-8 px-2.5 rounded-lg text-[11px] font-semibold flex items-center gap-1 shrink-0 transition ${
                                isDirty
                                  ? 'bg-emerald-600 hover:bg-emerald-500 text-white shadow-sm'
                                  : 'bg-studio-panel border border-studio-border text-studio-muted'
                              }`}
                            >
                              {isSaving ? (
                                <Loader2 className="w-3 h-3 animate-spin" />
                              ) : needsReview ? (
                                <Save className="w-3 h-3" />
                              ) : (
                                <CheckCircle2 className="w-3 h-3 text-emerald-500" />
                              )}
                              <span>{isDirty ? '保存校对' : !savedTarget ? '待填写' : needsReview ? '确认校对' : '已校对'}</span>
                            </button>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              );
            })
          )}
        </div>
      </div>
    </div>
  );
};
