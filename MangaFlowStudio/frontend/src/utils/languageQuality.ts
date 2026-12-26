import { studioApi } from '../api/client';
import type { LocalizationStatusResponse } from '../types/studio';

export function languageReview(status: LocalizationStatusResponse | null, lang: string) {
  const quality = status?.language_quality?.[lang];
  const total = status?.total_bubbles ?? 0;
  const filled = quality?.filled_count ?? status?.language_coverage?.[lang] ?? 0;
  const verified = quality?.verified_count ?? 0;
  const warnings = quality?.warnings ?? [];
  const fallback = quality?.fallback_used ?? false;
  const ready = !!quality?.publish_ready && total > 0 && verified === total && filled === total
    && !quality.needs_review_count && !fallback && !warnings.length;
  return { total, filled, verified, warnings, fallback, ready, known: !!quality };
}

// Canvas shortcuts and print / video exports also bypass the localization dialog.
export async function confirmLanguageUse(
  projectId: string,
  lang: string,
  action: '预览' | '导出',
  current?: LocalizationStatusResponse | null,
) {
  if (lang === 'zh') return true;
  const status = current ?? await studioApi.getProjectLocalization(projectId).catch(() => null);
  const review = languageReview(status, lang);
  if (review.ready) return true;
  const summary = review.known
    ? `已填充 ${review.filled}/${review.total}，已校对 ${review.verified}/${review.total}。`
    : '暂时无法确认校对进度。';
  const issues = review.warnings.length ? review.warnings.join('\n')
    : review.fallback ? '含离线草稿，请逐条核对。' : '建议先核对译文和原稿。';
  return window.confirm(`${lang.toUpperCase()} 版尚未确认可发布。\n${summary}\n${issues}\n仍要${action}该版本吗？`);
}
