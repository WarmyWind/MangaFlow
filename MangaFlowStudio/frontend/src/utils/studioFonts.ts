import { studioApi } from '../api/client';
import type { StudioFontItem, StudioFontsResponse } from '../types/studio';

const STYLE_ELEMENT_ID = 'mf-studio-fonts';
const LOADED_FAMILIES = new Set<string>();

function escapeCssStr(value: string): string {
  return value.replace(/\\/g, '\\\\').replace(/"/g, '\\"');
}

function buildFontFaceRule(font: StudioFontItem): string {
  const fam = escapeCssStr(font.css_family);
  const url = escapeCssStr(font.file_url);
  const localParts = (font.local_names || [])
    .filter(Boolean)
    .map((n) => `local("${escapeCssStr(n)}")`);

  let srcParts: string[] = [];
  if (font.source === 'system' && localParts.length > 0) {
    srcParts = [...localParts];
    // Chromium OTS rejects .ttc collections over HTTP, whereas Windows system local() resolves them instantly
    if (font.format !== 'collection' && url) {
      const fmtHint = font.format === 'opentype' ? ' format("opentype")' : ' format("truetype")';
      srcParts.push(`url("${url}")${fmtHint}`);
    }
  } else if (url) {
    const fmtHint =
      font.format === 'opentype'
        ? ' format("opentype")'
        : font.format === 'truetype'
          ? ' format("truetype")'
          : '';
    srcParts.push(`url("${url}")${fmtHint}`);
  }

  if (srcParts.length === 0) return '';

  const weightDecl = font.is_variable ? '\n  font-weight: 100 900;' : '';
  return `@font-face {\n  font-family: "${fam}";\n  src: ${srcParts.join(', ')};${weightDecl}\n  font-display: swap;\n}`;
}

/**
 * Inject or update `<style id="mf-studio-fonts">` with `@font-face` declarations for every registered font.
 */
export function injectStudioFontStyles(fonts: StudioFontItem[]): void {
  if (typeof document === 'undefined' || !document.head) return;
  const rules = fonts
    .filter((f) => Boolean(f.file_url) && Boolean(f.css_family))
    .map(buildFontFaceRule)
    .filter(Boolean);

  let styleEl = document.getElementById(STYLE_ELEMENT_ID) as HTMLStyleElement | null;
  if (!styleEl) {
    styleEl = document.createElement('style');
    styleEl.id = STYLE_ELEMENT_ID;
    document.head.appendChild(styleEl);
  }
  styleEl.textContent = rules.join('\n\n');
}

async function withTimeout<T>(promise: Promise<T>, ms: number): Promise<T | undefined> {
  return new Promise((resolve) => {
    let settled = false;
    const timer = window.setTimeout(() => {
      if (!settled) {
        settled = true;
        resolve(undefined);
      }
    }, ms);
    promise
      .then((val) => {
        if (!settled) {
          settled = true;
          window.clearTimeout(timer);
          resolve(val);
        }
      })
      .catch(() => {
        if (!settled) {
          settled = true;
          window.clearTimeout(timer);
          resolve(undefined);
        }
      });
  });
}

/**
 * Explicitly request the browser Font Loading API to download & activate a registered font
 * so Fabric.js Canvas2D draws real glyph outlines on first paint.
 */
export async function preloadStudioFont(font: StudioFontItem, timeoutMs = 3500): Promise<void> {
  if (typeof document === 'undefined' || !('fonts' in document)) return;
  if (!font?.css_family || LOADED_FAMILIES.has(font.css_family)) return;
  try {
    const sample = '求求你不要扔掉我漫画对白旁白';
    await withTimeout(document.fonts.load(`28px "${font.css_family}"`, sample), timeoutMs);
    LOADED_FAMILIES.add(font.css_family);
  } catch {
    // non-fatal: fallback stack still renders cleanly
  }
}

/**
 * Bootstrap Studio Font Library: fetch `/api/workbench/fonts`, inject `@font-face` rules,
 * preload bundled commercial CJK fonts, and await `document.fonts.ready`.
 */
export async function loadStudioFontsCatalog(
  onFontsReady?: () => void,
): Promise<StudioFontsResponse> {
  const catalog = await studioApi.listFonts();
  injectStudioFontStyles(catalog.fonts);

  if (typeof document !== 'undefined' && 'fonts' in document) {
    // Trigger background download of bundled commercial manga fonts so canvas renders them immediately
    const bundled = catalog.fonts.filter((f) => f.bundled);
    void Promise.all(bundled.map((f) => preloadStudioFont(f, 5000)))
      .then(() => withTimeout(document.fonts.ready, 2500))
      .then(() => {
        onFontsReady?.();
      });
  }

  return catalog;
}

function normalizeToken(raw: string): string {
  return raw
    .trim()
    .replace(/^["']|["']$/g, '')
    .trim()
    .toLowerCase();
}

function compactKey(raw: string): string {
  return normalizeToken(raw).replace(/[^a-z0-9\u4e00-\u9fff]+/g, '');
}

const LEGACY_TOKEN_TO_ID: Record<string, string> = {
  'noto serif sc': 'noto_serif_sc',
  'songti sc': 'noto_serif_sc',
  'noto sans sc': 'noto_sans_sc',
  'pingfang sc': 'noto_sans_sc',
  kaiti: 'simkai',
  stkaiti: 'simkai',
  youyuan: 'chill_round',
  simhei: 'simhei',
  simsun: 'simsun',
  fangsong: 'simfang',
  'microsoft yahei': 'msyh',
  dengxian: 'deng',
  'yu gothic': 'yugoth_m',
  'yu mincho': 'yumin',
  'ud digi kyokasho n-b': 'ud_kyokasho_b',
  'ud digi kyokasho n-r': 'ud_kyokasho_r',
  'ud digi kyokasho n': 'ud_kyokasho_r',
  chillround: 'chill_round',
  chillroundm: 'chill_round',
  'lxgw wenkai': 'lxgw_wenkai',
  lxgwwenkai: 'lxgw_wenkai',
  'smiley sans': 'smiley_sans',
  smileysans: 'smiley_sans',
};

/**
 * Find the registered `StudioFontItem` corresponding to a font ID, CSS family, or full fallback stack.
 */
export function findMatchingStudioFont(
  fontSpec: string | undefined | null,
  fonts: StudioFontItem[],
): StudioFontItem | undefined {
  if (!fontSpec || fonts.length === 0) return undefined;
  const raw = String(fontSpec).trim();
  if (!raw) return undefined;

  const tokens = raw
    .split(',')
    .map(normalizeToken)
    .filter(Boolean);

  for (const tok of tokens) {
    if (tok === 'serif' || tok === 'sans-serif' || tok === 'monospace') continue;
    const direct = fonts.find(
      (f) =>
        f.id.toLowerCase() === tok ||
        f.css_family.toLowerCase() === tok ||
        f.name.toLowerCase() === tok ||
        f.fallback_stack.toLowerCase() === raw.toLowerCase(),
    );
    if (direct) return direct;

    const legacyId = LEGACY_TOKEN_TO_ID[tok] || LEGACY_TOKEN_TO_ID[compactKey(tok)];
    if (legacyId) {
      const byLegacy = fonts.find((f) => f.id === legacyId);
      if (byLegacy) return byLegacy;
    }

    const tokCompact = compactKey(tok);
    if (tokCompact.length >= 4) {
      const fuzzy = fonts.find(
        (f) =>
          compactKey(f.id) === tokCompact ||
          compactKey(f.css_family) === tokCompact ||
          (f.local_names || []).some((ln) => compactKey(ln) === tokCompact),
      );
      if (fuzzy) return fuzzy;
    }
  }

  return undefined;
}

/**
 * Convert any stored `font_family` (font ID, `MF_*` family, or CSS stack) into a browser-ready CSS font stack.
 */
export function resolveCanvasFontFamily(
  fontSpec: string | undefined | null,
  fonts: StudioFontItem[],
  fallback = '"MF_ChillRound", "Noto Serif SC", "SimSun", serif',
): string {
  if (!fontSpec || !String(fontSpec).trim()) return fallback;
  const match = findMatchingStudioFont(fontSpec, fonts);
  if (match) return match.fallback_stack;
  return String(fontSpec).trim();
}

/**
 * Preload the matching `@font-face` for a font spec so Fabric.js renders it crisply immediately.
 */
export async function ensureFontSpecLoaded(
  fontSpec: string | undefined | null,
  fonts: StudioFontItem[],
): Promise<void> {
  const match = findMatchingStudioFont(fontSpec, fonts);
  if (match) {
    await preloadStudioFont(match, 4000);
  }
}

export function groupStudioFonts(fonts: StudioFontItem[]): {
  bundled: StudioFontItem[];
  user: StudioFontItem[];
  system: StudioFontItem[];
} {
  const bundled: StudioFontItem[] = [];
  const user: StudioFontItem[] = [];
  const system: StudioFontItem[] = [];
  for (const f of fonts) {
    if (f.bundled || f.source === 'bundled') bundled.push(f);
    else if (f.source === 'user') user.push(f);
    else system.push(f);
  }
  return { bundled, user, system };
}
