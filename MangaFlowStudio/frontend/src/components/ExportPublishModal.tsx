import { confirmLanguageUse, languageReview } from '../utils/languageQuality';
import type { LocalizationStatusResponse } from '../types/studio';
import React, { useEffect, useState } from 'react';
import {
  AlertTriangle,
  BookOpen,
  Check,
  Download,
  ExternalLink,
  FileArchive,
  FileText,
  Film,
  Globe2,
  Loader2,
  Play,
  Smartphone,
  Sparkles,
  X,
} from 'lucide-react';
import { ApiError, studioApi } from '../api/client';
import { AnimaticVideoStudioCard } from './AnimaticVideoStudioCard';
import { LANG_META_FALLBACK } from './LocalizationModal';
import { SpatialExportReveal, SpatialPosterCard, playSuccessAura } from './spatial2100';
import type { CollectorBundleResponse, ProjectDetail, ProjectExportResponse } from '../types/studio';

interface ExportPublishModalProps {
  open: boolean;
  project: ProjectDetail | null;
  currentPage?: number;
  onClose: () => void;
  onExported?: (res: ProjectExportResponse) => Promise<void> | void;
  onToast: (msg: string, kind?: 'info' | 'success' | 'error') => void;
}

type ExportFormatKey = 'pdf' | 'webtoon' | 'cbz' | 'animatic_html';

export const ExportPublishModal: React.FC<ExportPublishModalProps> = ({
  open,
  project,
  currentPage = 1,
  onClose,
  onExported,
  onToast,
}) => {
  const [webtoonWidth, setWebtoonWidth] = useState<number>(800);
  const [webtoonGutter, setWebtoonGutter] = useState<number>(36);
  const [animaticAspect, setAnimaticAspect] = useState<'16:9' | '9:16'>('16:9');
  const [exportLang, setExportLang] = useState<string>('zh');
  const [recompose, setRecompose] = useState<boolean>(true);
  const [busyFmt, setBusyFmt] = useState<string>('');
  const [lastResult, setLastResult] = useState<ProjectExportResponse | null>(null);
  const [collectorBundle, setCollectorBundle] = useState<CollectorBundleResponse | null>(null);
  const [errorMsg, setErrorMsg] = useState<string>('');
  const [localization, setLocalization] = useState<LocalizationStatusResponse | null>(null);
  useEffect(() => {
    setLocalization(null);
    if (!open || !project?.id) return;
    let stale = false;
    void studioApi.getProjectLocalization(project.id).then((data) => {
      if (!stale) setLocalization(data);
    }).catch(() => { /* Unknown review status still requires confirmation. */ });
    return () => { stale = true; };
  }, [open, project?.id, project?.active_language]);
  const review = languageReview(localization, exportLang);

  useEffect(() => {
    if (!open) return;
    setLastResult(null);
    setCollectorBundle(null);
    setErrorMsg('');
    setBusyFmt('');
    setExportLang(project?.active_language || 'zh');
  }, [open, project?.id, project?.active_language]);

  if (!open || !project) return null;

  const pdfUrl = lastResult?.pdf_url ?? project.pdf_url ?? null;
  const webtoonUrl = lastResult?.webtoon_url ?? project.webtoon_url ?? null;
  const webtoonUrls = lastResult?.webtoon_urls?.length
    ? lastResult.webtoon_urls
    : project.webtoon_urls || (webtoonUrl ? [webtoonUrl] : []);
  const cbzUrl = lastResult?.cbz_url ?? project.cbz_url ?? null;
  const animaticUrl = lastResult?.animatic_html_url ?? project.animatic_html_url ?? null;
  const desuZipUrl = lastResult?.desu_zip_url ?? null;
  const availableLangs = project.available_languages?.length ? project.available_languages : ['zh'];

  const runExport = async (target: ExportFormatKey | 'all') => {
    setBusyFmt(target);
    setErrorMsg('');
    try {
      if (!await confirmLanguageUse(project.id, exportLang, '导出')) return;
      const request = (allowDraft: boolean) => studioApi.exportProjectFormats(project.id, {
        allow_draft: allowDraft,
        format: target,
        formats: target === 'all' ? ['pdf', 'webtoon', 'cbz', 'animatic_html'] : [target],
        language: exportLang,
        aspect: animaticAspect,
        webtoon_width: webtoonWidth,
        webtoon_gutter: webtoonGutter,
        recompose,
      });
      let res: ProjectExportResponse;
      try {
        res = await request(false);
      } catch (error) {
        if (!(error instanceof ApiError) || error.code !== 'incomplete_artwork') throw error;
        if (!window.confirm(error.message + '\n是否另存为草稿？草稿不会替换正式版。')) return;
        res = await request(true);
      }
      setLastResult(res);
      await onExported?.(res);
      playSuccessAura();
      const langTag = exportLang && exportLang !== 'zh' ? ` (${exportLang.toUpperCase()} 版)` : '';
      const label =
        target === 'all'
          ? `全部 4 种发布格式（PDF + 条漫 + CBZ + 离线动态漫画 HTML5）导出完成${langTag}！`
          : target === 'pdf'
            ? `高清印刷 PDF 导出完成${langTag}！`
            : target === 'webtoon'
              ? `手机条漫长图 PNG 导出完成（共 ${res.webtoon_urls?.length || 1} 张）${langTag}！`
              : target === 'animatic_html'
                ? `离线动态漫画 HTML5 导出完成（共 ${res.animatic_beats || project.pages.length} 镜）${langTag}！`
                : `通用漫画包 CBZ 导出完成${langTag}！`;
      onToast(res.draft ? '已另存为草稿，仍需补齐分格。' : label, res.draft ? 'info' : 'success');
    } catch (e) {
      const msg = e instanceof Error ? e.message : String(e);
      setErrorMsg(msg);
      onToast(`导出失败: ${msg}`, 'error');
    } finally {
      setBusyFmt('');
    }
  };

  const runCollectorBundle = async () => {
    setBusyFmt('collector_bundle');
    setErrorMsg('');
    try {
      if (!await confirmLanguageUse(project.id, project.active_language || 'zh', '导出')) return;
      const res = await studioApi.exportCollectorBundle(project.id);
      setCollectorBundle(res);
      playSuccessAura();
      onToast(`漫画典藏包打包完成（内含 ${res.included_count} 项交付物）！`, 'success');
    } catch (e) {
      const msg = e instanceof Error ? e.message : String(e);
      setErrorMsg(msg);
      onToast(`典藏打包失败: ${msg}`, 'error');
    } finally {
      setBusyFmt('');
    }
  };

  return (
    <div
      data-testid="export-publish-modal"
      className="fixed inset-0 z-50 spatial-modal-backdrop flex items-center justify-center p-4"
      onClick={onClose}
    >
      <div
        className="w-full max-w-5xl max-h-[90vh] rounded-2xl spatial-modal-sheet border border-studio-borderStrong flex flex-col overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="h-14 px-5 border-b border-studio-border flex items-center justify-between gap-3 shrink-0">
          <div className="flex items-center gap-2.5 min-w-0">
            <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-emerald-500 to-teal-600 flex items-center justify-center shadow-sm shrink-0">
              <Download className="w-4 h-4 text-white" />
            </div>
            <div className="min-w-0">
              <h2 className="text-sm font-semibold text-studio-text truncate">
                多格式商业出版与发布中心 · {project.title}
              </h2>
              <p className="text-[11px] text-studio-muted">
                共 {project.pages.length} 页 · 支持动态漫画视频 MP4 + AI 配音、印刷 PDF、手机长条漫 PNG、电子漫画包 CBZ 与离线动态漫画 HTML5
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            {/* Publishing Language Edition Selector */}
            <label className="flex items-center gap-1.5 text-xs text-studio-secondary bg-studio-surface border border-studio-border rounded-lg px-2.5 h-8">
              <Globe2 className="w-3.5 h-3.5 studio-accent-text shrink-0" />
              <span className="hidden sm:inline whitespace-nowrap">出版语言版本</span>
              <select
                data-testid="export-language-select"
                value={exportLang}
                onChange={(e) => setExportLang(e.target.value)}
                className="bg-transparent text-xs font-semibold text-studio-text outline-none cursor-pointer"
              >
                {LANG_META_FALLBACK.map((m) => (
                  <option key={m.code} value={m.code} className="bg-studio-panel text-studio-text">
                    {m.short} · {m.native}
                    {availableLangs.includes(m.code) ? ' · 已有译轨' : ''}
                  </option>
                ))}
              </select>
            </label>

            <button
              type="button"
              data-testid="export-modal-close-btn"
              onClick={onClose}
              className="w-8 h-8 rounded-lg hover:bg-studio-surface flex items-center justify-center text-studio-muted hover:text-studio-text transition"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>

        {project.pages.some((page) => page.completed_panels < page.total_panels || !page.total_panels) && (
          <div role="status" className="px-5 py-2 studio-badge-amber text-[13px]">
            有页面尚未绘制完整，发布前请补齐分格。静态漫画和 HTML 可另存为草稿。
          </div>
        )}
        {exportLang !== 'zh' && !review.ready && (
          <div data-testid="export-language-warning" role="status"
            className="px-5 py-2 flex items-center justify-between gap-2 studio-badge-amber text-[13px]">
            <span>
              {exportLang.toUpperCase()} {review.fallback ? '含离线草稿' : '尚未确认可发布'}
              {review.known && ` · 已填充 ${review.filled}/${review.total} · 已校对 ${review.verified}/${review.total}`}
              ，请复核后再导出。
            </span>
            <button type="button" className="underline shrink-0 font-semibold" onClick={() => setExportLang('zh')}>
              切回中文原稿
            </button>
          </div>
        )}

        {/* Body */}
        <div className="flex-1 min-h-0 overflow-y-auto studio-scroll p-4 space-y-3">
          {/* Flagship 5th Card (Featured Top): True MP4 Dynamic Animatic + AI Voiceover + BGM Studio + gflow */}
          <AnimaticVideoStudioCard
            project={project}
            currentPage={currentPage}
            exportLang={exportLang}
            onChangeExportLang={setExportLang}
            onToast={onToast}
          />

          {/* 4 Classic Publishing Format Cards (Consistent 3D Tilt + Glow with p-1.5 tilt safety margin!) */}
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 p-1">
            {/* Format 1: Print-Ready PDF */}
            <div
              data-testid="export-card-pdf"
              data-glow-card=""
              data-tilt-card=""
              className="rounded-xl spatial-inspector-card border border-studio-border p-3.5 flex flex-col gap-2.5 hover:border-studio-borderStrong"
            >
              <div className="tilt-foil" aria-hidden="true" />
              {/* Visual Preview SVG */}
              <div className="h-22 rounded-lg bg-studio-app border border-studio-border flex items-center justify-center relative overflow-hidden">
                <div className="flex items-center gap-1.5">
                  <div className="w-11 h-14 rounded-sm bg-white border border-slate-300 shadow-md p-1 flex flex-col gap-1">
                    <div className="h-4 rounded-[2px] bg-indigo-500/80" />
                    <div className="flex-1 grid grid-cols-2 gap-1">
                      <div className="rounded-[2px] bg-slate-200" />
                      <div className="rounded-[2px] bg-indigo-200" />
                    </div>
                  </div>
                  <div className="w-11 h-14 rounded-sm bg-white border border-slate-300 shadow-md p-1 flex flex-col gap-1">
                    <div className="flex-1 grid grid-cols-2 gap-1">
                      <div className="rounded-[2px] bg-slate-200" />
                      <div className="rounded-[2px] bg-rose-200" />
                    </div>
                    <div className="h-4 rounded-[2px] bg-slate-800/80" />
                  </div>
                </div>
                <span className="absolute top-1.5 right-1.5 px-1.5 py-0.5 rounded bg-emerald-700 text-white text-[9.5px] font-bold">
                  PDF
                </span>
              </div>

              <div className="space-y-1">
                <div className="text-xs font-semibold text-studio-text flex items-center gap-1.5">
                  <BookOpen className="w-3.5 h-3.5 text-emerald-500" />
                  <span>高清印刷版</span>
                </div>
                <p className="text-[11px] text-studio-muted leading-relaxed">
                  完整双页/单页出版排版，矢量清晰嵌字，适合实体打印、投稿审稿与桌面阅读。
                </p>
              </div>

              <div className="mt-auto space-y-1.5 pt-1">
                <button
                  type="button"
                  data-testid="export-run-pdf-btn"
                  disabled={Boolean(busyFmt) || project.pages.length === 0}
                  onClick={() => void runExport('pdf')}
                  className="w-full h-8 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-semibold flex items-center justify-center gap-1.5 disabled:opacity-50 transition"
                >
                  {busyFmt === 'pdf' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <FileText className="w-3.5 h-3.5" />}
                  <span>{pdfUrl ? '重新生成 PDF' : '立即生成 PDF'}</span>
                </button>
                {pdfUrl && (
                  <a
                    data-testid="export-download-pdf-link"
                    href={pdfUrl}
                    target="_blank"
                    rel="noreferrer"
                    className="w-full h-8 rounded-lg studio-badge-emerald text-xs font-semibold flex items-center justify-center gap-1.5 hover:opacity-90 transition"
                  >
                    <Download className="w-3.5 h-3.5" />
                    <span>下载 / 预览 PDF</span>
                    <ExternalLink className="w-3 h-3" />
                  </a>
                )}
              </div>
            </div>

            {/* Format 2: Mobile Webtoon Long-Strip PNG */}
            <div
              data-testid="export-card-webtoon"
              data-glow-card=""
              data-tilt-card=""
              className="rounded-xl spatial-inspector-card border border-studio-border p-3.5 flex flex-col gap-2.5 hover:border-studio-borderStrong"
            >
              <div className="tilt-foil" aria-hidden="true" />
              {/* Visual Preview SVG */}
              <div className="h-22 rounded-lg bg-studio-app border border-studio-border flex items-center justify-center relative overflow-hidden">
                <div className="w-12 h-20 rounded-xl bg-slate-900 border-2 border-slate-600 p-1 shadow-lg flex flex-col gap-1 overflow-hidden">
                  <div className="w-4 h-0.5 rounded-full bg-slate-600 mx-auto mb-0.5" />
                  <div className="h-4 rounded-[2px] bg-gradient-to-r from-sky-400 to-indigo-500" />
                  <div className="h-5 rounded-[2px] bg-gradient-to-r from-pink-400 to-rose-400" />
                  <div className="h-4 rounded-[2px] bg-gradient-to-r from-amber-300 to-orange-400" />
                </div>
                <span className="absolute top-1.5 right-1.5 px-1.5 py-0.5 rounded bg-indigo-700 text-white text-[9.5px] font-bold">
                  PNG 长图
                </span>
              </div>

              <div className="space-y-1">
                <div className="text-xs font-semibold text-studio-text flex items-center gap-1.5">
                  <Smartphone className="w-3.5 h-3.5 studio-accent-text" />
                  <span>手机长条漫</span>
                </div>
                <p className="text-[11px] text-studio-muted leading-relaxed">
                  纵向无缝拼接所有分镜页，留白间距柔和，直发小红书、公众号、快看与 B 站漫画。
                </p>
              </div>

              {/* Compact Width / Gutter Controls */}
              <div className="grid grid-cols-2 gap-1.5 text-[10.5px]">
                <label className="space-y-0.5">
                  <span className="text-studio-muted block">宽度 (px)</span>
                  <select
                    data-testid="export-webtoon-width-select"
                    value={webtoonWidth}
                    onChange={(e) => setWebtoonWidth(Number(e.target.value))}
                    className="studio-select w-full h-7 px-1.5 text-[11px] font-mono"
                  >
                    <option value={800}>800px</option>
                    <option value={1080}>1080px</option>
                    <option value={1200}>1200px</option>
                  </select>
                </label>
                <label className="space-y-0.5">
                  <span className="text-studio-muted block">页间距 (px)</span>
                  <select
                    data-testid="export-webtoon-gutter-select"
                    value={webtoonGutter}
                    onChange={(e) => setWebtoonGutter(Number(e.target.value))}
                    className="studio-select w-full h-7 px-1.5 text-[11px] font-mono"
                  >
                    <option value={20}>20px</option>
                    <option value={36}>36px</option>
                    <option value={64}>64px</option>
                  </select>
                </label>
              </div>

              <div className="mt-auto space-y-1.5 pt-1">
                <button
                  type="button"
                  data-testid="export-run-webtoon-btn"
                  disabled={Boolean(busyFmt) || project.pages.length === 0}
                  onClick={() => void runExport('webtoon')}
                  className="w-full h-8 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-semibold flex items-center justify-center gap-1.5 disabled:opacity-50 transition"
                >
                  {busyFmt === 'webtoon' ? (
                    <Loader2 className="w-3.5 h-3.5 animate-spin" />
                  ) : (
                    <Smartphone className="w-3.5 h-3.5" />
                  )}
                  <span>{webtoonUrl ? '重新生成条漫长图' : '生成手机条漫 PNG'}</span>
                </button>
                {webtoonUrls.length > 0 && (
                  <div className="flex flex-col gap-1">
                    {webtoonUrls.slice(0, 3).map((u, idx) => (
                      <a
                        key={u}
                        data-testid={idx === 0 ? 'export-download-webtoon-link' : undefined}
                        href={u}
                        download
                        target="_blank"
                        rel="noreferrer"
                        className="w-full h-8 rounded-lg studio-badge-indigo text-xs font-semibold flex items-center justify-center gap-1.5 hover:opacity-90 transition"
                      >
                        <Download className="w-3.5 h-3.5" />
                        <span>
                          {webtoonUrls.length > 1 ? `下载条漫长图 #${idx + 1}` : '下载条漫长图 PNG'}
                        </span>
                      </a>
                    ))}
                  </div>
                )}
              </div>
            </div>

            {/* Format 3: Universal CBZ Archive */}
            <div
              data-testid="export-card-cbz"
              data-glow-card=""
              data-tilt-card=""
              className="rounded-xl spatial-inspector-card border border-studio-border p-3.5 flex flex-col gap-2.5 hover:border-studio-borderStrong"
            >
              <div className="tilt-foil" aria-hidden="true" />
              {/* Visual Preview SVG */}
              <div className="h-22 rounded-lg bg-studio-app border border-studio-border flex items-center justify-center relative overflow-hidden">
                <div className="relative w-14 h-14 rounded-xl studio-badge-amber flex flex-col items-center justify-center shadow-md">
                  <FileArchive className="w-6 h-6 studio-amber-text" />
                  <span className="text-[9.5px] font-mono font-bold studio-amber-text mt-0.5">.CBZ</span>
                </div>
                <span className="absolute top-1.5 right-1.5 px-1.5 py-0.5 rounded bg-amber-700 text-white text-[9.5px] font-bold">
                  CBZ
                </span>
              </div>

              <div className="space-y-1">
                <div className="text-xs font-semibold text-studio-text flex items-center gap-1.5">
                  <FileArchive className="w-3.5 h-3.5 studio-amber-text" />
                  <span>电子漫画包</span>
                </div>
                <p className="text-[11px] text-studio-muted leading-relaxed">
                  国际通用 ComicBook ZIP 格式，原生兼容 Tachiyomi / Mihon / Panels / Kindle 等专业阅读器。
                </p>
              </div>

              <div className="mt-auto space-y-1.5 pt-1">
                <button
                  type="button"
                  data-testid="export-run-cbz-btn"
                  disabled={Boolean(busyFmt) || project.pages.length === 0}
                  onClick={() => void runExport('cbz')}
                  className="w-full h-8 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-semibold flex items-center justify-center gap-1.5 disabled:opacity-50 transition"
                >
                  {busyFmt === 'cbz' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <FileArchive className="w-3.5 h-3.5" />}
                  <span>{cbzUrl ? '重新打包 CBZ' : '立即打包 CBZ'}</span>
                </button>
                {cbzUrl && (
                  <a
                    data-testid="export-download-cbz-link"
                    href={cbzUrl}
                    download
                    className="w-full h-8 rounded-lg studio-badge-amber text-xs font-semibold flex items-center justify-center gap-1.5 hover:opacity-90 transition"
                  >
                    <Download className="w-3.5 h-3.5" />
                    <span>下载通用漫画包 .cbz</span>
                  </a>
                )}
              </div>
            </div>

            {/* Format 4: Self-Contained Offline Living Manga HTML5 Player */}
            <div
              data-testid="export-card-animatic"
              data-glow-card=""
              data-tilt-card=""
              className="rounded-xl spatial-inspector-card border border-studio-border p-3.5 flex flex-col gap-2.5 hover:border-studio-borderStrong"
            >
              <div className="tilt-foil" aria-hidden="true" />
              {/* Visual Preview SVG */}
              <div className="h-22 rounded-lg bg-studio-app border border-studio-border flex items-center justify-center relative overflow-hidden">
                <div className="w-22 h-14 rounded-lg bg-slate-900 border border-indigo-400/50 shadow-lg flex flex-col justify-between p-1.5 relative overflow-hidden">
                  <div className="flex-1 rounded bg-gradient-to-br from-indigo-500/40 via-purple-500/35 to-rose-500/40 flex items-center justify-center">
                    <div className="w-5 h-5 rounded-full bg-white/90 text-indigo-700 flex items-center justify-center shadow">
                      <Play className="w-2.5 h-2.5 fill-current ml-0.5" />
                    </div>
                  </div>
                  <div className="h-1.5 rounded-full bg-white/20 overflow-hidden mt-1">
                    <div className="w-2/3 h-full bg-rose-400 rounded-full" />
                  </div>
                </div>
                <span className="absolute top-1.5 right-1.5 px-1.5 py-0.5 rounded bg-rose-700 text-white text-[9.5px] font-bold">
                  HTML5
                </span>
              </div>

              <div className="space-y-1">
                <div className="text-xs font-semibold text-studio-text flex items-center gap-1.5">
                  <Film className="w-3.5 h-3.5 studio-rose-text" />
                  <span>离线动态漫画</span>
                </div>
                <p className="text-[11px] text-studio-muted leading-relaxed">
                  单文件离线动态漫画（真实分格页 + 原位动态格子 + 16:9/9:16 切换），浏览器打开即看！
                </p>
              </div>

              <label className="space-y-0.5 text-[10.5px]">
                <span className="text-studio-muted block">默认画幅比例</span>
                <select
                  data-testid="export-animatic-aspect-select"
                  value={animaticAspect}
                  onChange={(e) => setAnimaticAspect(e.target.value as '16:9' | '9:16')}
                  className="studio-select w-full h-7 px-1.5 text-[11px]"
                >
                  <option value="16:9">16:9 横屏动态漫画</option>
                  <option value="9:16">9:16 抖音/小红书竖屏动态漫画</option>
                </select>
              </label>

              <div className="mt-auto space-y-1.5 pt-1">
                <button
                  type="button"
                  data-testid="export-run-animatic-btn"
                  disabled={Boolean(busyFmt) || project.pages.length === 0}
                  onClick={() => void runExport('animatic_html')}
                  className="w-full h-8 rounded-lg bg-gradient-to-r from-rose-600 to-indigo-600 hover:from-rose-500 hover:to-indigo-500 text-white text-xs font-semibold flex items-center justify-center gap-1.5 disabled:opacity-50 transition"
                >
                  {busyFmt === 'animatic_html' ? (
                    <Loader2 className="w-3.5 h-3.5 animate-spin" />
                  ) : (
                    <Film className="w-3.5 h-3.5" />
                  )}
                  <span>{animaticUrl ? '重新生成动态漫画 HTML5' : '生成离线动态漫画 HTML5'}</span>
                </button>
                {animaticUrl && (
                  <a
                    data-testid="export-download-animatic-link"
                    href={animaticUrl}
                    target="_blank"
                    rel="noreferrer"
                    className="w-full h-8 rounded-lg studio-badge-rose text-xs font-semibold flex items-center justify-center gap-1.5 hover:opacity-90 transition"
                  >
                    <Play className="w-3.5 h-3.5" />
                    <span>打开 / 下载动态漫画 .html</span>
                    <ExternalLink className="w-3 h-3" />
                  </a>
                )}
              </div>
            </div>
          </div>

          {/* One-Click Export All Bar */}
          <div className="rounded-xl bg-studio-surface/75 border border-studio-border p-3.5 flex items-center justify-between gap-3 flex-wrap">
            <label className="flex items-center gap-2 text-xs text-studio-secondary cursor-pointer">
              <input
                type="checkbox"
                checked={recompose}
                onChange={(e) => setRecompose(e.target.checked)}
                className="accent-indigo-500 rounded"
              />
              <span>导出前自动使用最新气泡与字体重新合页（推荐）</span>
            </label>

            <div className="flex items-center gap-2">
              {desuZipUrl && (
                <a
                  href={desuZipUrl}
                  download
                  className="h-9 px-3 rounded-lg bg-studio-panel hover:bg-studio-hover border border-studio-border text-xs font-medium text-studio-secondary hover:text-studio-text flex items-center gap-1.5"
                >
                  <FileArchive className="w-3.5 h-3.5" />
                  <span>分层工程包 .zip</span>
                </a>
              )}
              <button
                type="button"
                data-testid="export-collector-bundle-btn"
                disabled={Boolean(busyFmt) || project.pages.length === 0}
                onClick={() => void runCollectorBundle()}
                className="h-9 px-3 rounded-lg studio-soft-indigo-btn text-xs font-semibold flex items-center gap-1.5 disabled:opacity-50 active:scale-[0.98] transition"
                title="将已生成的 PDF / CBZ / 条漫 / HTML5 / 动态漫画 MP4 打包成漫画典藏包 ZIP"
              >
                {busyFmt === 'collector_bundle' ? (
                  <Loader2 className="w-3.5 h-3.5 animate-spin" />
                ) : (
                  <FileArchive className="w-3.5 h-3.5" />
                )}
                <span>漫画典藏包 (.ZIP)</span>
              </button>
              <button
                type="button"
                data-testid="export-run-all-btn"
                disabled={Boolean(busyFmt) || project.pages.length === 0}
                onClick={() => void runExport('all')}
                className="spatial-cta-energy h-9 px-4 rounded-lg bg-gradient-to-r from-indigo-600 to-violet-600 hover:from-indigo-500 hover:to-violet-500 text-white text-xs font-semibold flex items-center gap-1.5 shadow-sm disabled:opacity-50 active:scale-[0.985] transition"
              >
                {busyFmt === 'all' ? (
                  <Loader2 className="w-3.5 h-3.5 animate-spin" />
                ) : (
                  <Sparkles className="w-3.5 h-3.5" />
                )}
                <span>一键打包全部 4 种发布格式</span>
              </button>
            </div>
          </div>

          {errorMsg && (
            <div
              data-testid="export-error-banner"
              className="rounded-xl studio-error-banner px-3.5 py-2.5 text-xs flex items-start gap-2"
            >
              <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
              <div className="min-w-0 flex-1 space-y-0.5">
                <div className="font-semibold">导出失败，请检查后重试</div>
                <div className="text-[11px] opacity-90 break-words leading-relaxed">{errorMsg}</div>
              </div>
              <button
                type="button"
                onClick={() => setErrorMsg('')}
                className="p-0.5 rounded hover:bg-black/10 shrink-0"
                title="关闭错误提示"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            </div>
          )}

          {collectorBundle && (
            <SpatialExportReveal
              open
              variant="banner"
              title={project.title}
              subtitle={`漫画典藏包已封装（含 ${collectorBundle.included_count} 项漫画与动态版交付物）`}
              coverUrl={collectorBundle.cover_url || project.pages[0]?.composed_url || project.pages[0]?.preview_url || null}
              formatLabel="COLLECTOR ZIP"
              fileSizeBytes={collectorBundle.size_bytes}
              pageCount={collectorBundle.pages || project.pages.length}
              livingCount={collectorBundle.living_panels_count}
              downloadUrl={collectorBundle.download_url}
              downloadFilename={collectorBundle.filename}
              autoPlaySound={false}
              onDismiss={() => setCollectorBundle(null)}
            />
          )}

          {lastResult && (
            <div
              data-testid="export-success-banner"
              className="rounded-xl qa-pill-green px-3.5 py-2.5 text-xs flex items-center gap-2"
            >
              <Check className="w-4 h-4 shrink-0" />
              <span>
                导出成功！已完成 {lastResult.formats_exported.map((f) => f.toUpperCase()).join(' / ')}（共 {lastResult.pages} 页），点击上方对应卡片即可直接下载。
              </span>
            </div>
          )}

          {/* Project 2100 Collectible 1200x1600 Social Release Poster & Collector Bundle Studio */}
          <SpatialPosterCard
            projectId={project.id}
            title={project.title}
            coverUrl={project.pages[0]?.composed_url || project.pages[0]?.preview_url || null}
            pageCount={project.pages.length}
            compact
            onToast={onToast}
          />
        </div>
      </div>
    </div>
  );
};
