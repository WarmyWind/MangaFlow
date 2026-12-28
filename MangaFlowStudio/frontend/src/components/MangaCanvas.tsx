import {
  forwardRef,
  useCallback,
  useEffect,
  useImperativeHandle,
  useRef,
  useState,
} from 'react';
import {
  Canvas,
  Circle,
  FabricImage,
  FabricObject,
  FabricText,
  Group,
  Line,
  Path,
  Point,
  Polygon,
  Rect,
  Shadow,
  Textbox,
  type TPointerEventInfo,
} from 'fabric';
import { Sparkles, FolderOpen, GitBranch, ShieldCheck, Compass, ArrowLeftRight, X } from 'lucide-react';
import { AmbientBackdrop } from './AmbientBackdrop';
import { HolographicBookShowcase, ProjectGalleryDeck, QuantumCanvasField } from './spatial2100';
import { BUILTIN_STARTER_STORIES } from './StarterStoriesStrip';
import { FALLBACK_SFX_STYLES } from './VisualJuiceStudioCard';
import { resolveCanvasFontFamily } from '../utils/studioFonts';
import type {
  PageScene,
  PanelFxLayer,
  ProjectSummary,
  SceneBubble,
  ScenePanel,
  SceneSticker,
  SfxStylePreset,
  StarterStoryItem,
  StudioFontItem,
  StudioTool,
  ThemeMode,
} from '../types/studio';

export interface MangaCanvasHandle {
  zoomIn: () => void;
  zoomOut: () => void;
  zoomFit: () => void;
  zoom100: () => void;
  zoomTo: (scale: number) => void;
  exportPagePngDataUrl: () => string | null;
}

interface MangaCanvasProps {
  scene: PageScene | null;
  panelImageOverrides: Record<string, string>;
  selectedPanelId: string | null;
  selectedBubbleId: string | null;
  selectedStickerId?: string | null;
  swapSourcePanelId?: string | null;
  activeTool: StudioTool;
  theme: ThemeMode;
  modalsOpen?: boolean;
  fonts?: StudioFontItem[];
  fontsRevision?: number;
  sfxStyles?: SfxStylePreset[];
  onSelectPanel: (panelId: string) => void;
  onSelectBubble: (bubbleId: string | null) => void;
  onSelectSticker?: (stickerId: string | null) => void;
  onBubblesModified: (nextBubbles: SceneBubble[], label: string) => void;
  onStickersModified?: (nextStickers: SceneSticker[], label: string) => void;
  onCancelSwapMode?: () => void;
  onZoomChange: (zoom: number) => void;
  onOpenWizard: () => void;
  onSelectStarterStory?: (story: StarterStoryItem) => void;
  onStartSpotlightTour?: () => void;
  onOpenGuidedPipeline?: () => void;
  starterStories?: StarterStoryItem[];
  projects?: ProjectSummary[];
  recentProject?: ProjectSummary | null;
  onOpenRecentProject?: (projectId: string) => void;
}

// Tagged Fabric metadata extension
interface TaggedFabricObject extends FabricObject {
  mfRole?: 'paper' | 'panel' | 'panel-fx' | 'panel-border' | 'panel-highlight' | 'sticker' | 'bubble';
  mfPanelId?: string;
  mfGenParams?: unknown;
  mfBubbleId?: string;
  mfStickerId?: string;
}

// 1:1 Procedural Panel FX Vector Overlay Builder (clipped strictly inside each panel's polygon!)
function buildPanelFxGroup(
  panel: ScenePanel,
  fx: PanelFxLayer,
  clipPoly: Polygon,
): Group | null {
  const [rx, ry, rw, rh] = panel.rect;
  const intensity = Math.max(0.1, Math.min(1.0, fx.intensity ?? 0.7));
  const density = Math.max(0.1, Math.min(1.0, fx.density ?? 0.6));
  const color = fx.color || (fx.type === 'flash_burst' ? '#ffffff' : '#111111');
  const cx = rx + rw * (fx.center_x ?? 0.5);
  const cy = ry + rh * (fx.center_y ?? 0.5);
  const diag = Math.hypot(rw, rh);
  const objs: FabricObject[] = [];

  if (fx.type === 'focus_lines') {
    const count = Math.round(32 + density * 44);
    const innerR = Math.min(rw, rh) * (0.28 + (1 - intensity) * 0.14);
    const outerR = diag * 0.9;
    for (let i = 0; i < count; i++) {
      const a = (i / count) * Math.PI * 2 + (i % 3) * 0.014;
      const spread = 0.012 + (i % 4) * 0.004 * intensity;
      const rIn = innerR * (0.85 + (i % 5) * 0.06);
      const pTip = { x: cx + Math.cos(a) * rIn, y: cy + Math.sin(a) * rIn };
      const pL = { x: cx + Math.cos(a - spread) * outerR, y: cy + Math.sin(a - spread) * outerR };
      const pR = { x: cx + Math.cos(a + spread) * outerR, y: cy + Math.sin(a + spread) * outerR };
      objs.push(
        new Polygon([pTip, pL, pR], {
          fill: color,
          opacity: Math.min(0.92, 0.38 + intensity * 0.52),
          strokeWidth: 0,
        }),
      );
    }
  } else if (fx.type === 'speed_lines') {
    const count = Math.round(22 + density * 34);
    const rad = ((fx.angle ?? -18) * Math.PI) / 180;
    const dx = Math.cos(rad);
    const dy = Math.sin(rad);
    const nx = -dy;
    const ny = dx;
    const span = diag * 0.65;
    for (let i = 0; i < count; i++) {
      const t = (i / Math.max(1, count - 1) - 0.5) * 2;
      // Leave center corridor slightly cleaner so characters stay crisp!
      const edgeWeight = Math.min(1, Math.abs(t) * 1.35);
      if (edgeWeight < 0.28 && i % 2 === 0) continue;
      const bx = cx + nx * t * span;
      const by = cy + ny * t * span;
      const halfLen = diag * (0.35 + (i % 3) * 0.16);
      objs.push(
        new Line([bx - dx * halfLen, by - dy * halfLen, bx + dx * halfLen, by + dy * halfLen], {
          stroke: color,
          strokeWidth: (1.5 + (i % 3) * 1.4) * (0.6 + intensity * 0.6),
          opacity: Math.min(0.88, (0.28 + intensity * 0.52) * Math.max(0.45, edgeWeight)),
        }),
      );
    }
  } else if (fx.type === 'screentone_vignette') {
    const step = Math.max(16, Math.round(30 - density * 12));
    const maxD = Math.hypot(rw * 0.5, rh * 0.5);
    for (let y = ry + step * 0.5; y < ry + rh; y += step) {
      for (let x = rx + step * 0.5; x < rx + rw; x += step) {
        const dNorm = Math.hypot(x - cx, y - cy) / Math.max(1, maxD);
        if (dNorm < 0.52) continue;
        const r = Math.min(step * 0.42, (dNorm - 0.48) * step * 0.55 * intensity);
        if (r < 1.2) continue;
        objs.push(
          new Circle({
            left: x,
            top: y,
            radius: r,
            originX: 'center',
            originY: 'center',
            fill: color,
            opacity: Math.min(0.72, (dNorm - 0.45) * 0.85 * intensity),
          }),
        );
      }
    }
  } else if (fx.type === 'flash_burst') {
    const count = Math.round(24 + density * 28);
    const outerR = diag * 0.85;
    for (let i = 0; i < count; i++) {
      const a = (i / count) * Math.PI * 2;
      const spread = 0.025 + (i % 3) * 0.012;
      const pTip = { x: cx, y: cy };
      const pL = { x: cx + Math.cos(a - spread) * outerR, y: cy + Math.sin(a - spread) * outerR };
      const pR = { x: cx + Math.cos(a + spread) * outerR, y: cy + Math.sin(a + spread) * outerR };
      objs.push(
        new Polygon([pTip, pL, pR], {
          fill: color,
          opacity: Math.min(0.65, 0.16 + intensity * 0.34),
          strokeWidth: 0,
        }),
      );
    }
    objs.push(
      new Circle({
        left: cx,
        top: cy,
        radius: Math.min(rw, rh) * (0.14 + intensity * 0.12),
        originX: 'center',
        originY: 'center',
        fill: color,
        opacity: Math.min(0.75, 0.25 + intensity * 0.4),
      }),
    );
  }

  if (objs.length === 0) return null;
  const grp = new Group(objs, {
    clipPath: clipPoly,
    selectable: false,
    evented: false,
  }) as Group & TaggedFabricObject;
  grp.mfRole = 'panel-fx';
  grp.mfPanelId = panel.id;
  return grp;
}

// 1:1 Vector Emotion Sticker Group Builder (draggable, scalable, rotatable on Fabric Canvas!)
function buildStickerGroup(sticker: SceneSticker): Group {
  const sz = Math.max(24, Math.min(240, sticker.size || 64));
  const scale = sz / 36;
  const col = sticker.color || '#ef4444';
  const children: FabricObject[] = [];

  if (sticker.kind === 'anger_vein') {
    children.push(
      new Path(
        'M -7 -12 Q -3 -3 -12 -7 M 7 -12 Q 3 -3 12 -7 M -7 12 Q -3 3 -12 7 M 7 12 Q 3 3 12 7',
        {
          fill: '',
          stroke: '#ffffff',
          strokeWidth: 6.5,
          strokeLineCap: 'round',
          originX: 'center',
          originY: 'center',
        },
      ),
      new Path(
        'M -7 -12 Q -3 -3 -12 -7 M 7 -12 Q 3 -3 12 -7 M -7 12 Q -3 3 -12 7 M 7 12 Q 3 3 12 7',
        {
          fill: '',
          stroke: col,
          strokeWidth: 3.4,
          strokeLineCap: 'round',
          originX: 'center',
          originY: 'center',
        },
      ),
    );
  } else if (sticker.kind === 'sweat_drop') {
    children.push(
      new Path('M 0 -14 C 6 -5 10 1 10 6 A 10 10 0 1 1 -10 6 C -10 1 -6 -5 0 -14 Z', {
        fill: col || '#38bdf8',
        stroke: '#111111',
        strokeWidth: 2.2,
        originX: 'center',
        originY: 'center',
      }),
      new Circle({
        left: -3,
        top: 4,
        radius: 2.4,
        fill: '#ffffff',
        originX: 'center',
        originY: 'center',
      }),
    );
  } else if (sticker.kind === 'sparkle') {
    children.push(
      new Path('M 0 -15 L 3.5 -3.5 L 15 0 L 3.5 3.5 L 0 15 L -3.5 3.5 L -15 0 L -3.5 -3.5 Z', {
        fill: col || '#facc15',
        stroke: '#111111',
        strokeWidth: 2,
        originX: 'center',
        originY: 'center',
      }),
    );
  } else if (sticker.kind === 'shock_bolt') {
    children.push(
      new Path('M 3 -15 L -10 2 L -1 2 L -4 15 L 10 -3 L 1 -3 Z', {
        fill: col || '#f59e0b',
        stroke: '#111111',
        strokeWidth: 2,
        strokeLineJoin: 'round',
        originX: 'center',
        originY: 'center',
      }),
    );
  } else if (sticker.kind === 'heart_pop') {
    children.push(
      new Path('M 0 13 C -8 6 -13 1 -13 -5 A 6.5 6.5 0 0 1 0 -8 A 6.5 6.5 0 0 1 13 -5 C 13 1 8 6 0 13 Z', {
        fill: col || '#f43f5e',
        stroke: '#111111',
        strokeWidth: 2,
        originX: 'center',
        originY: 'center',
      }),
    );
  } else {
    // gloom_lines
    children.push(
      new Path('M -11 -13 L -11 13 M -5 -14 L -5 11 M 1 -12 L 1 14 M 7 -14 L 7 10 M 12 -11 L 12 12', {
        fill: '',
        stroke: col || '#334155',
        strokeWidth: 2.8,
        strokeLineCap: 'round',
        originX: 'center',
        originY: 'center',
      }),
    );
  }

  const grp = new Group(children, {
    left: sticker.x,
    top: sticker.y,
    originX: 'center',
    originY: 'center',
    scaleX: scale,
    scaleY: scale,
    angle: sticker.rotation || 0,
    opacity: sticker.opacity ?? 1,
    selectable: true,
    hasControls: true,
    hasBorders: true,
    borderColor: '#10b981',
    cornerColor: '#ffffff',
    cornerStrokeColor: '#10b981',
    cornerStyle: 'circle',
    cornerSize: 8,
    transparentCorners: false,
    padding: 4,
  }) as Group & TaggedFabricObject;
  grp.mfRole = 'sticker';
  grp.mfStickerId = sticker.id;
  return grp;
}

// True vertical CJK presentation forms for authentic manga typesetting (BB-QA-R1-06 + BB-UX-R1-15)
const VERTICAL_CHAR_MAP: Record<string, string> = {
  '「': '﹁',
  '」': '﹂',
  '『': '﹃',
  '』': '﹄',
  '“': '﹁',
  '”': '﹂',
  '‘': '﹁',
  '’': '﹂',
  '（': '︵',
  '）': '︶',
  '(': '︵',
  ')': '︶',
  '《': '︽',
  '》': '︾',
  '【': '︻',
  '】': '︼',
  '〈': '︿',
  '〉': '﹀',
  '—': '︱',
  '–': '︱',
  '―': '︱',
  '－': '︱',
  '-': '︱',
  '…': '⋮',
  '⋯': '⋮',
  '～': '︱',
  '~': '︱',
  '：': '︰',
  ':': '︰',
};
const VERTICAL_SHIFT_CHARS = new Set(['。', '，', '、', '.', ',']);
const VERTICAL_KINSOKU_NO_START = new Set(
  Array.from('。！？，、；：︰﹂﹄︶︾︼﹀」』）】》!?,.;:)]'),
);
const VERTICAL_KINSOKU_NO_END = new Set(
  Array.from('﹁﹃︵︽︻︿「『（【《“‘(['),
);

// Atomic CJK + ASCII tokenizer matching backend `compositor._tokenize_cjk_atomic` 1:1
// so model codes (`PR3-7150`, `RX-78-2`, `v2.0`) NEVER split mid-code in the live canvas!
const OCR_SPLIT_CODE_RE = /(?<![A-Za-z0-9])([A-Za-z]{1,5}\d*[-_]\d+)\s+(\d{1,5})(?=$|[\u3400-\u9fff\s，。！？；：、,.!?)）])/g;

function isAsciiAlnum(ch: string): boolean {
  if (!ch) return false;
  const c = ch.charCodeAt(0);
  return (c >= 48 && c <= 57) || (c >= 65 && c <= 90) || (c >= 97 && c <= 122);
}

function isAsciiRunToken(tok: string): boolean {
  return tok.length >= 2 && isAsciiAlnum(tok[0]) && /^[\x21-\x7e]+$/.test(tok);
}

function verticalTokenCells(tok: string): number {
  if (tok === '⋮⋮' || tok === '……' || tok === '——') return 2.0;
  if (tok === '？！' || tok === '！？' || tok === '！！' || tok === '？？') return 1.0;
  if (tok.length === 2 && /^[A-Za-z0-9]{2}$/.test(tok)) return 1.0;
  if (tok.length >= 3 && isAsciiRunToken(tok)) {
    return Math.min(10.0, Math.max(1.8, tok.length * 0.64));
  }
  return 1.0;
}

function tokenizeVerticalCjkAtomic(line: string): string[] {
  const tokens: string[] = [];
  const chars = Array.from(line);
  const n = chars.length;
  let i = 0;
  while (i < n) {
    const pair = i + 1 < n ? chars[i] + chars[i + 1] : '';
    if (pair === '……' || pair === '——' || pair === '？！' || pair === '！？' || pair === '！！' || pair === '？？') {
      tokens.push(pair === '……' ? '⋮⋮' : pair);
      i += 2;
    } else if (isAsciiAlnum(chars[i])) {
      let j = i + 1;
      while (j < n) {
        if (isAsciiAlnum(chars[j])) {
          j += 1;
        } else if (
          '.-_:,/'.includes(chars[j]) &&
          j + 1 < n &&
          isAsciiAlnum(chars[j + 1]) &&
          (!',:'.includes(chars[j]) || (/\d/.test(chars[j - 1]) && /\d/.test(chars[j + 1])))
        ) {
          j += 1;
        } else {
          break;
        }
      }
      if (j < n && chars[j] === '%') j += 1;
      tokens.push(chars.slice(i, j).join(''));
      i = j;
    } else {
      tokens.push(VERTICAL_CHAR_MAP[chars[i]] || chars[i]);
      i += 1;
    }
  }
  return tokens;
}

export function layoutVerticalColumns(rawText: string, maxCharsPerCol: number): string[][] {
  const clean = (rawText || '')
    .replace(OCR_SPLIT_CODE_RE, '$1$2')
    .replace(/\.{2,}/g, '……')
    .replace(/(?<!…)…(?!…)/g, '……')
    .trim();
  if (!clean) return [[' ']];
  const maxC = Math.max(3, maxCharsPerCol);
  const columns: string[][] = [];

  for (const para of clean.split(/\r?\n/)) {
    if (!para) {
      columns.push([' ']);
      continue;
    }
    const rawTokens = tokenizeVerticalCjkAtomic(para);
    // Expand `⋮⋮` back into 2 vertical dot cells while keeping multi-char ASCII codes atomic!
    const atoms: { items: string[]; cells: number; first: string }[] = rawTokens.map((t) =>
      t === '⋮⋮'
        ? { items: ['⋮', '⋮'], cells: 2.0, first: '⋮' }
        : { items: [t], cells: verticalTokenCells(t), first: t[0] || '' },
    );
    let cur: string[] = [];
    let curCells = 0;
    for (const atom of atoms) {
      const isHanging = atom.items.length === 1 && atom.items[0].length === 1 && VERTICAL_KINSOKU_NO_START.has(atom.first);
      if (cur.length === 0 && isHanging && columns.length > 0) {
        columns[columns.length - 1].push(...atom.items);
        continue;
      }
      if (cur.length > 0 && curCells + atom.cells > maxC + 0.05 && !isHanging) {
        if (VERTICAL_KINSOKU_NO_END.has(cur[cur.length - 1])) {
          const moved = cur.pop()!;
          if (cur.length > 0) columns.push(cur);
          cur = [moved, ...atom.items];
          curCells = verticalTokenCells(moved) + atom.cells;
        } else {
          columns.push(cur);
          cur = [...atom.items];
          curCells = atom.cells;
        }
      } else {
        cur.push(...atom.items);
        curCells += atom.cells;
      }
    }
    if (cur.length > 0) columns.push(cur);
  }
  return columns.length > 0 ? columns : [[' ']];
}

if (typeof window !== 'undefined') {
  (window as unknown as Record<string, unknown>).__mfLayoutVerticalColumns = layoutVerticalColumns;
}

interface VerticalTextProps {
  text: string;
  fontSize: number;
  fontFamily: string;
  fontWeight: number | string;
  fill: string;
  stroke?: string;
  strokeWidth?: number;
  width: number;
  height: number;
}

/**
 * Custom Fabric v6 object rendering true Japanese/CJK vertical RTL columns
 * with vertical presentation forms (﹁/﹂/⋮/︱) & strict CJK kinsoku rules.
 */
class VerticalMangaText extends FabricObject {
  static override type = 'vertical-manga-text';

  declare text: string;
  declare fontSize: number;
  declare fontFamily: string;
  declare fontWeight: number | string;
  declare textStroke: string;
  declare textStrokeWidth: number;

  constructor(opts: VerticalTextProps) {
    super({
      left: 0,
      top: 0,
      width: opts.width,
      height: opts.height,
      originX: 'center',
      originY: 'center',
      fill: opts.fill,
      strokeWidth: 0,
      objectCaching: false,
    });
    this.text = opts.text;
    this.fontSize = opts.fontSize;
    this.fontFamily = opts.fontFamily;
    this.fontWeight = opts.fontWeight;
    this.textStroke = opts.stroke || '';
    this.textStrokeWidth = opts.strokeWidth || 0;
  }

  override _render(ctx: CanvasRenderingContext2D) {
    const raw = (this.text || '').trim();
    if (!raw) return;

    const fs = Math.max(10, this.fontSize || 24);
    const charStep = fs * 1.12;
    const colStep = fs * 1.32;
    const maxColHeight = Math.max(fs * 2.2, (this.height || 120) - fs * 0.4);
    const maxCharsPerCol = Math.max(3, Math.floor(maxColHeight / charStep));

    const columns = layoutVerticalColumns(raw, maxCharsPerCol);
    const totalCols = columns.length;
    const totalW = (totalCols - 1) * colStep;
    const startX = totalW / 2;

    ctx.save();
    ctx.font = `${this.fontWeight || 600} ${fs}px ${this.fontFamily || '"Noto Serif SC", serif'}`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.lineJoin = 'round';

    columns.forEach((colChars, colIdx) => {
      const cx = startX - colIdx * colStep;
      const totalCells = colChars.reduce((acc, t) => acc + verticalTokenCells(t), 0);
      const colH = Math.max(0, totalCells * charStep);
      let cursorY = -colH / 2;

      colChars.forEach((ch) => {
        const tCells = verticalTokenCells(ch);
        const spanPx = tCells * charStep;
        const cy = cursorY + spanPx / 2;
        cursorY += spanPx;
        ctx.save();
        if (ch.length >= 3 && isAsciiRunToken(ch)) {
          // 90° CW rotated unbroken alphanumeric code (e.g. `PR3-7150`, `RX-78-2`, `v2.0`) matching backend!
          ctx.translate(cx, cy);
          ctx.rotate(Math.PI / 2);
          const measured = ctx.measureText(ch).width || spanPx;
          const fitScale = measured > spanPx * 0.94 ? (spanPx * 0.94) / measured : 1;
          if (fitScale < 0.99) ctx.scale(fitScale, fitScale);
          if (this.textStroke && this.textStrokeWidth > 0) {
            ctx.strokeStyle = this.textStroke;
            ctx.lineWidth = this.textStrokeWidth;
            ctx.strokeText(ch, 0, 0);
          }
          ctx.fillStyle = String(this.fill || '#111111');
          ctx.fillText(ch, 0, 0);
        } else if (
          (ch.length === 2 && /^[A-Za-z0-9]{2}$/.test(ch)) ||
          ch === '？！' ||
          ch === '！？' ||
          ch === '！！' ||
          ch === '？？'
        ) {
          // Tate-chu-yoko (纵中横): upright side-by-side pair inside 1 vertical cell
          const subFs = Math.max(9, Math.round(fs * 0.78));
          ctx.font = `${this.fontWeight || 600} ${subFs}px ${this.fontFamily || '"Noto Serif SC", serif'}`;
          if (this.textStroke && this.textStrokeWidth > 0) {
            ctx.strokeStyle = this.textStroke;
            ctx.lineWidth = this.textStrokeWidth;
            ctx.strokeText(ch, cx, cy);
          }
          ctx.fillStyle = String(this.fill || '#111111');
          ctx.fillText(ch, cx, cy);
        } else if (ch === '——') {
          const lineW = Math.max(2, fs * 0.09);
          ctx.fillStyle = String(this.fill || '#111111');
          ctx.fillRect(cx - lineW / 2, cy - spanPx * 0.44, lineW, spanPx * 0.88);
        } else if (ch === '⋮') {
          // Draw 3 crisp vertical ink dots directly (100% font-independent! BB-UX-R2-03)
          const r = Math.max(1.5, fs * 0.085);
          const span = fs * 0.29;
          ctx.fillStyle = String(this.fill || '#111111');
          for (const dy of [-span, 0, span]) {
            ctx.beginPath();
            ctx.arc(cx, cy + dy, r, 0, Math.PI * 2);
            ctx.fill();
          }
        } else if (ch === '﹁' || ch === '「' || ch === '﹂' || ch === '」' || ch === '﹃' || ch === '『' || ch === '﹄' || ch === '』') {
          // Crisp bold vector vertical corner brackets matching lettering_export.py 100% (BB-QA-R3-02)
          const fillCol = String(this.fill || '#111111');
          ctx.fillStyle = fillCol;
          const w = Math.max(2, Math.round(fs * 0.095));
          const capW = fs * 0.6;
          const hookH = fs * 0.38;
          const x0 = cx - capW * 0.5;
          const x1 = cx + capW * 0.5;
          if (ch === '﹁' || ch === '「') {
            const y0 = cy - fs * 0.08;
            ctx.fillRect(x0, y0, capW, w);
            ctx.fillRect(x1 - w, y0, w, hookH);
          } else if (ch === '﹂' || ch === '」') {
            const y1 = cy + fs * 0.08;
            const y0 = y1 - hookH;
            ctx.fillRect(x0, y0, w, hookH);
            ctx.fillRect(x0, y1 - w, capW, w);
          } else if (ch === '﹃' || ch === '『') {
            const t = Math.max(2, Math.round(fs * 0.068));
            const off = Math.max(t + 2, Math.round(fs * 0.15));
            const y0 = cy - fs * 0.1;
            const hTot = hookH + t;
            ctx.fillRect(x0, y0, capW, t);
            ctx.fillRect(x1 - t, y0, t, hTot);
            ctx.fillRect(x0, y0 + off, capW - off, t);
            ctx.fillRect(x1 - off - t, y0 + off, t, hTot - off);
            ctx.fillRect(x0, y0, t, off + t);
            ctx.fillRect(x1 - off - t, y0 + hTot - t, off + t, t);
          } else {
            const t = Math.max(2, Math.round(fs * 0.068));
            const off = Math.max(t + 2, Math.round(fs * 0.15));
            const y1 = cy + fs * 0.1;
            const hTot = hookH + t;
            const y0 = y1 - hTot;
            ctx.fillRect(x0, y0, t, hTot);
            ctx.fillRect(x0, y1 - t, capW, t);
            ctx.fillRect(x0 + off, y0, t, hTot - off);
            ctx.fillRect(x0 + off, y1 - off - t, capW - off, t);
            ctx.fillRect(x0, y0, off + t, t);
            ctx.fillRect(x1 - t, y1 - off - t, t, off + t);
          }
        } else if (VERTICAL_SHIFT_CHARS.has(ch)) {
          const sx = cx + fs * 0.28;
          const sy = cy - fs * 0.28;
          if (this.textStroke && this.textStrokeWidth > 0) {
            ctx.strokeStyle = this.textStroke;
            ctx.lineWidth = this.textStrokeWidth;
            ctx.strokeText(ch, sx, sy);
          }
          ctx.fillStyle = String(this.fill || '#111111');
          ctx.fillText(ch, sx, sy);
        } else {
          if (this.textStroke && this.textStrokeWidth > 0) {
            ctx.strokeStyle = this.textStroke;
            ctx.lineWidth = this.textStrokeWidth;
            ctx.strokeText(ch, cx, cy);
          }
          ctx.fillStyle = String(this.fill || '#111111');
          ctx.fillText(ch, cx, cy);
        }
        ctx.restore();
      });
    });

    ctx.restore();
  }
}

function makeSuperellipsePoints(halfW: number, halfH: number, steps = 40): { x: number; y: number }[] {
  const pts: { x: number; y: number }[] = [];
  for (let i = 0; i < steps; i++) {
    const t = (2 * Math.PI * i) / steps;
    const ct = Math.cos(t);
    const st = Math.sin(t);
    pts.push({
      x: Math.sign(ct) * Math.pow(Math.abs(ct), 0.78) * halfW,
      y: Math.sign(st) * Math.pow(Math.abs(st), 0.78) * halfH,
    });
  }
  return pts;
}

function makeStarburstPoints(halfW: number, halfH: number, spikes = 18): { x: number; y: number }[] {
  const pts: { x: number; y: number }[] = [];
  const total = spikes * 2;
  for (let i = 0; i < total; i++) {
    const a = (2 * Math.PI * i) / total;
    const r = i % 2 === 0 ? 1.08 : 0.76;
    pts.push({
      x: Math.cos(a) * halfW * r,
      y: Math.sin(a) * halfH * r,
    });
  }
  return pts;
}

function makeScallopedCloudPath(halfW: number, halfH: number, bumps = 14): string {
  const pts: { x: number; y: number }[] = [];
  for (let i = 0; i < bumps; i++) {
    const a = (2 * Math.PI * i) / bumps;
    pts.push({
      x: Math.cos(a) * halfW * 0.92,
      y: Math.sin(a) * halfH * 0.92,
    });
  }
  let d = `M ${pts[0].x.toFixed(1)} ${pts[0].y.toFixed(1)}`;
  for (let i = 0; i < bumps; i++) {
    const p1 = pts[i];
    const p2 = pts[(i + 1) % bumps];
    const mx = (p1.x + p2.x) / 2;
    const my = (p1.y + p2.y) / 2;
    const len = Math.hypot(mx, my) || 1;
    const cx = mx + (mx / len) * Math.min(halfW, halfH) * 0.24;
    const cy = my + (my / len) * Math.min(halfW, halfH) * 0.24;
    d += ` Q ${cx.toFixed(1)} ${cy.toFixed(1)} ${p2.x.toFixed(1)} ${p2.y.toFixed(1)}`;
  }
  return d + ' Z';
}

function measureVerticalTextBounds(text: string, fontSize: number, maxBoxH: number): { w: number; h: number } {
  const raw = (text || '').trim();
  if (!raw) return { w: fontSize * 1.4, h: fontSize * 1.4 };
  const fs = Math.max(10, fontSize || 24);
  const charStep = fs * 1.14;
  const colStep = fs * 1.36;
  const maxColHeight = Math.max(fs * 2.2, maxBoxH);
  const maxCharsPerCol = Math.max(3, Math.floor(maxColHeight / charStep));
  const columns = layoutVerticalColumns(raw, maxCharsPerCol);
  const maxRows = Math.max(
    1,
    ...columns.map((c) => c.reduce((acc, tok) => acc + verticalTokenCells(tok), 0)),
  );
  return {
    w: Math.max(fs * 1.3, (columns.length - 1) * colStep + fs * 1.25),
    h: Math.max(fs * 1.3, maxRows * charStep + fs * 0.35),
  };
}

const KINSOKU_NO_START = new Set(Array.from('。！？，、；：」』）】》…—·~～,.!?;:)]'));

function measureTokenUnits(str: string): number {
  let u = 0;
  for (const ch of Array.from(str)) {
    const code = ch.charCodeAt(0);
    if (ch === ' ') u += 0.34;
    else if (code <= 0x7f) u += 0.56;
    else if (ch === '—' || ch === '…') u += 0.9;
    else u += 1.0;
  }
  return u;
}

function formatHorizontalCjkKinsoku(raw: string, fontSize: number, maxWidth: number): string {
  const text = (raw || '').trim();
  if (!text) return '';
  const maxUnits = Math.max(3, maxWidth / (fontSize * 1.02));
  const outLines: string[] = [];

  for (const para of text.split(/\r?\n/)) {
    if (!para) {
      outLines.push('');
      continue;
    }

    // Word-aware wrapping for English / Latin / Korean space-delimited scripts (prevents ugly mid-word splits!)
    const hasSpaces = /\s/.test(para);
    const latinOrHangul = /[A-Za-z\uAC00-\uD7AF]/.test(para);
    if (hasSpaces && latinOrHangul) {
      // Split by spaces while keeping em-dashes as soft break points
      const rawTokens = para.trim().split(/\s+/);
      const tokens: string[] = [];
      for (const tok of rawTokens) {
        if (tok.includes('—') && measureTokenUnits(tok) > maxUnits * 0.72) {
          const parts = tok.split('—');
          parts.forEach((p, idx) => {
            if (idx < parts.length - 1) tokens.push(`${p}—`);
            else if (p) tokens.push(p);
          });
        } else {
          tokens.push(tok);
        }
      }

      let line = '';
      let units = 0;
      for (const tok of tokens) {
        const tokUnits = measureTokenUnits(tok);
        const sep = line && !line.endsWith('—') ? ' ' : '';
        const sepUnits = sep ? 0.34 : 0;
        if (!line) {
          if (tokUnits <= maxUnits) {
            line = tok;
            units = tokUnits;
          } else {
            // Hard-break single overlong word only if it exceeds entire line width
            let cur = '';
            let curU = 0;
            for (const ch of Array.from(tok)) {
              const cu = measureTokenUnits(ch);
              if (cur && curU + cu > maxUnits) {
                outLines.push(cur);
                cur = ch;
                curU = cu;
              } else {
                cur += ch;
                curU += cu;
              }
            }
            line = cur;
            units = curU;
          }
        } else if (units + sepUnits + tokUnits <= maxUnits + 0.35) {
          line += sep + tok;
          units += sepUnits + tokUnits;
        } else {
          outLines.push(line);
          line = tok;
          units = tokUnits;
        }
      }
      if (line) outLines.push(line);
      continue;
    }

    const chars = Array.from(para);
    let line = '';
    let units = 0;

    for (let i = 0; i < chars.length; i++) {
      const ch = chars[i];
      const w = ch.charCodeAt(0) <= 0x7f ? 0.56 : 1.0;

      if (line.length > 0 && units + w > maxUnits) {
        if (KINSOKU_NO_START.has(ch)) {
          if (units + w <= maxUnits + 1.1) {
            line += ch;
            units += w;
            continue;
          }
          const arr = Array.from(line);
          if (arr.length >= 2) {
            const carried = arr.pop()!;
            outLines.push(arr.join(''));
            line = carried + ch;
            units = (carried.charCodeAt(0) <= 0x7f ? 0.56 : 1.0) + w;
            continue;
          }
        }
        outLines.push(line);
        line = ch;
        units = w;
      } else {
        line += ch;
        units += w;
      }
    }
    if (line) outLines.push(line);
  }
  return outLines.join('\n');
}

function buildBubbleGroup(
  bubble: SceneBubble,
  fonts: StudioFontItem[] = [],
  sfxStyles: SfxStylePreset[] = FALLBACK_SFX_STYLES,
): Group {
  const isVertical = bubble.orientation === 'vertical' && bubble.kind !== 'sfx' && bubble.kind !== 'title';
  const fs = Math.max(12, bubble.font_size || 28);
  const isSfx = bubble.kind === 'sfx';
  const isTitle = bubble.kind === 'title';
  const isRectBox = bubble.kind === 'narration' || bubble.kind === 'system_ui';

  // Resolve expressive SFX art preset if configured!
  const sfxPreset =
    (isSfx || isTitle) && bubble.sfx_style
      ? sfxStyles.find((s) => s.id === bubble.sfx_style) ||
        FALLBACK_SFX_STYLES.find((s) => s.id === bubble.sfx_style) ||
        null
      : null;

  // Compute generous safe inner padding so CJK text & punctuation NEVER touch or cross oval/cloud/shout strokes
  const padX = isSfx || isTitle ? 14 : isRectBox ? 20 : isVertical ? 26 : 32;
  const padY = isSfx || isTitle ? 12 : isRectBox ? 16 : isVertical ? 24 : 26;

  let bw = Math.max(72, bubble.width || 160);
  let bh = Math.max(56, bubble.height || 120);

  let textObj: FabricObject;
  const textFill = sfxPreset ? sfxPreset.fill : bubble.inverted ? '#ffffff' : '#111111';
  const sfxStroke =
    bubble.sfx_outline_color ||
    sfxPreset?.outline ||
    (bubble.inverted ? '#111111' : '#ffffff');
  const defaultFallback =
    isSfx || isTitle || bubble.kind === 'shout' || bubble.kind === 'system_ui'
      ? '"MF_SmileySans", "Noto Sans SC", "SimHei", sans-serif'
      : bubble.kind === 'narration'
        ? '"MF_LXGWWenKai", "KaiTi", "Noto Serif SC", serif'
        : '"MF_ChillRound", "Noto Serif SC", "SimSun", serif';
  const resolvedFontFamily = resolveCanvasFontFamily(bubble.font_family, fonts, defaultFallback);

  if (isVertical) {
    const measured = measureVerticalTextBounds(bubble.text || '', fs, Math.max(fs * 3.5, bh - padY * 2));
    bw = Math.max(bw, Math.ceil(measured.w + padX * 2));
    bh = Math.max(bh, Math.ceil(measured.h + padY * 2));
    textObj = new VerticalMangaText({
      text: bubble.text || '',
      fontSize: fs,
      fontFamily: resolvedFontFamily,
      fontWeight: bubble.font_weight || 600,
      fill: textFill,
      stroke: isSfx ? sfxStroke : undefined,
      strokeWidth: isSfx ? 8 : 0,
      width: Math.max(fs * 1.4, bw - padX * 2),
      height: Math.max(fs * 1.4, bh - padY * 2),
    });
  } else {
    const innerW = Math.max(fs * 2.5, bw - padX * 2);
    const kinsokuText = isSfx || isTitle ? bubble.text || '' : formatHorizontalCjkKinsoku(bubble.text || '', fs, innerW);
    const widestLinePx = Math.max(
      fs * 2.2,
      ...kinsokuText.split('\n').map((ln) => {
        let u = 0;
        for (const ch of Array.from(ln)) u += ch.charCodeAt(0) <= 0x7f ? 0.62 : 1.05;
        return Math.ceil(u * fs);
      }),
    );
    const boxTextW = Math.max(innerW, widestLinePx + 6);
    const tb = new Textbox(kinsokuText, {
      left: 0,
      top: 0,
      width: boxTextW,
      originX: 'center',
      originY: 'center',
      fontSize: fs,
      fontFamily: resolvedFontFamily,
      fontWeight: bubble.font_weight || (isSfx ? 900 : isTitle ? 800 : 600),
      fill: textFill,
      stroke: isSfx || isTitle ? sfxStroke : undefined,
      strokeWidth: isSfx ? (sfxPreset ? 10 : 9) : isTitle ? 6 : 0,
      paintFirst: 'stroke',
      strokeLineJoin: 'round',
      textAlign: 'center',
      lineHeight: 1.2,
      splitByGrapheme: true,
      scaleY: sfxPreset ? (bubble.sfx_scale_y || sfxPreset.scale_y || 1) : 1,
      skewX: sfxPreset ? (sfxPreset.skew_deg || 0) : 0,
      shadow:
        sfxPreset && bubble.sfx_shadow !== false
          ? new Shadow({
              color: sfxPreset.shadow_color || 'rgba(0,0,0,0.6)',
              blur: 3,
              offsetX: sfxPreset.shadow_dx || 4,
              offsetY: sfxPreset.shadow_dy || 5,
            })
          : undefined,
    });
    const measuredH = tb.calcTextHeight ? tb.calcTextHeight() : tb.height || fs * 1.5;
    bw = Math.max(bw, Math.ceil(boxTextW + padX * 2));
    bh = Math.max(bh, Math.ceil(measuredH + padY * 2));
    textObj = tb;
  }

  const hw = bw / 2;
  const hh = bh / 2;
  const fill = bubble.fill || (bubble.inverted ? '#111111' : '#ffffff');
  const stroke = bubble.stroke || (bubble.inverted ? '#ffffff' : '#111111');
  const strokeWidth = bubble.stroke_width || (bubble.kind === 'whisper' ? 2 : 3);

  const children: FabricObject[] = [];

  if (!isSfx && !isTitle) {
    if (isRectBox) {
      children.push(
        new Rect({
          left: 0,
          top: 0,
          width: bw,
          height: bh,
          originX: 'center',
          originY: 'center',
          fill,
          stroke,
          strokeWidth,
          rx: bubble.kind === 'system_ui' ? 6 : 0,
          ry: bubble.kind === 'system_ui' ? 6 : 0,
        }),
      );
    } else if (bubble.kind === 'shout') {
      children.push(
        new Polygon(makeStarburstPoints(hw * 1.08, hh * 1.08, 18), {
          left: 0,
          top: 0,
          originX: 'center',
          originY: 'center',
          fill,
          stroke,
          strokeWidth: Math.max(2.5, strokeWidth),
          strokeLineJoin: 'miter',
        }),
      );
    } else if (bubble.kind === 'thought') {
      children.push(
        new Path(makeScallopedCloudPath(hw * 1.05, hh * 1.05, 14), {
          left: 0,
          top: 0,
          originX: 'center',
          originY: 'center',
          fill,
          stroke,
          strokeWidth,
        }),
      );
    } else {
      const tailDir = bubble.tail_dir || '';
      const angleMap: Record<string, number> = {
        r: 0,
        br: (42 * Math.PI) / 180,
        b: (90 * Math.PI) / 180,
        bl: (138 * Math.PI) / 180,
        l: Math.PI,
        tl: (-138 * Math.PI) / 180,
        t: (-90 * Math.PI) / 180,
        tr: (-42 * Math.PI) / 180,
      };
      const hasTail = tailDir in angleMap;
      if (hasTail) {
        const theta = angleMap[tailDir] ?? (138 * Math.PI) / 180;
        const dAng = (12 * Math.PI) / 180;
        const tailLen = Math.min(28, Math.max(18, Math.min(hw, hh) * 0.34));
        const p1 = { x: Math.cos(theta - dAng) * hw * 0.96, y: Math.sin(theta - dAng) * hh * 0.96 };
        const p2 = { x: Math.cos(theta + dAng) * hw * 0.96, y: Math.sin(theta + dAng) * hh * 0.96 };
        const tip = { x: Math.cos(theta) * (hw + tailLen), y: Math.sin(theta) * (hh + tailLen) };
        children.push(
          new Polygon([p1, tip, p2], {
            left: (p1.x + tip.x + p2.x) / 3,
            top: (p1.y + tip.y + p2.y) / 3,
            originX: 'center',
            originY: 'center',
            fill,
            stroke,
            strokeWidth,
            strokeLineJoin: 'round',
          }),
        );
      }
      children.push(
        new Polygon(makeSuperellipsePoints(hw, hh, 44), {
          left: 0,
          top: 0,
          originX: 'center',
          originY: 'center',
          fill,
          stroke,
          strokeWidth,
          strokeDashArray: bubble.kind === 'whisper' ? [10, 7] : undefined,
        }),
      );
      if (hasTail) {
        // Inner white fill cap erasing ONLY the outer perimeter seam (never touches text zone! BB-QA-R2-02)
        const theta = angleMap[tailDir] ?? (138 * Math.PI) / 180;
        const dIn = (9.5 * Math.PI) / 180;
        const tailLen = Math.min(24, Math.max(14, Math.min(hw, hh) * 0.28));
        const ip1 = { x: Math.cos(theta - dIn) * (hw - strokeWidth), y: Math.sin(theta - dIn) * (hh - strokeWidth) };
        const ip2 = { x: Math.cos(theta + dIn) * (hw - strokeWidth), y: Math.sin(theta + dIn) * (hh - strokeWidth) };
        const itip = { x: Math.cos(theta) * (hw + tailLen - strokeWidth), y: Math.sin(theta) * (hh + tailLen - strokeWidth) };
        children.push(
          new Polygon([ip1, itip, ip2], {
            left: (ip1.x + itip.x + ip2.x) / 3,
            top: (ip1.y + itip.y + ip2.y) / 3,
            originX: 'center',
            originY: 'center',
            fill,
            strokeWidth: 0,
          }),
        );
      }
    }
  }

  children.push(textObj);

  const grp = new Group(children, {
    left: bubble.x,
    top: bubble.y,
    originX: 'center',
    originY: 'center',
    angle: bubble.rotation || 0,
    selectable: true,
    hasControls: true,
    hasBorders: true,
    borderColor: '#6366f1',
    cornerColor: '#ffffff',
    cornerStrokeColor: '#6366f1',
    cornerStyle: 'circle',
    cornerSize: 8,
    transparentCorners: false,
    padding: 4,
  }) as Group & TaggedFabricObject;

  grp.mfRole = 'bubble';
  grp.mfBubbleId = bubble.id;
  return grp;
}

interface InlineEditState {
  bubbleId: string;
  text: string;
  orientation: 'vertical' | 'horizontal';
  left: number;
  top: number;
  width: number;
  height: number;
  fontSize: number;
  fontFamily: string;
  inverted: boolean;
}

export const MangaCanvas = forwardRef<MangaCanvasHandle, MangaCanvasProps>(
  (
    {
      scene,
      panelImageOverrides,
      selectedPanelId,
      selectedBubbleId,
      selectedStickerId = null,
      swapSourcePanelId = null,
      activeTool,
      theme,
      modalsOpen = false,
      fonts = [],
      fontsRevision = 0,
      sfxStyles = FALLBACK_SFX_STYLES,
      onSelectPanel,
      onSelectBubble,
      onSelectSticker,
      onBubblesModified,
      onStickersModified,
      onCancelSwapMode,
      onZoomChange,
      onOpenWizard,
      onSelectStarterStory,
      onStartSpotlightTour,
      onOpenGuidedPipeline,
      starterStories = [],
      projects = [],
      recentProject = null,
      onOpenRecentProject,
    },
    ref,
  ) => {
    const containerRef = useRef<HTMLDivElement>(null);
    const canvasElRef = useRef<HTMLCanvasElement>(null);
    const fabricRef = useRef<Canvas | null>(null);
    const sceneRef = useRef<PageScene | null>(scene);
    const fontsRef = useRef<StudioFontItem[]>(fonts);
    const activeToolRef = useRef<StudioTool>(activeTool);
    const modalsOpenRef = useRef(modalsOpen);
    const selectedPanelIdRef = useRef<string | null>(selectedPanelId);
    const selectedBubbleIdRef = useRef<string | null>(selectedBubbleId);
    const spaceHeldRef = useRef(false);
    const isPanningRef = useRef(false);
    const panLastRef = useRef<{ x: number; y: number }>({ x: 0, y: 0 });
    const renderSeqRef = useRef(0);
    const hasAutoFittedPageKeyRef = useRef<string>('');
    const highlightObjRef = useRef<Polygon | null>(null);
    const panelGeomMapRef = useRef<Map<string, { relPts: { x: number; y: number }[]; minX: number; minY: number }>>(new Map());
    const imgCacheRef = useRef<Map<string, HTMLImageElement>>(new Map());

    const [inlineEdit, setInlineEdit] = useState<InlineEditState | null>(null);
    const [stageCursor, setStageCursor] = useState<'default' | 'grab' | 'grabbing'>('default');
    const inlineRef = useRef<HTMLTextAreaElement>(null);

    sceneRef.current = scene;
    fontsRef.current = fonts;
    activeToolRef.current = activeTool;
    modalsOpenRef.current = modalsOpen;
    selectedPanelIdRef.current = selectedPanelId;
    selectedBubbleIdRef.current = selectedBubbleId;

    const callbacksRef = useRef({
      onSelectPanel,
      onSelectBubble,
      onSelectSticker,
      onBubblesModified,
      onStickersModified,
      onZoomChange,
    });
    callbacksRef.current = {
      onSelectPanel,
      onSelectBubble,
      onSelectSticker,
      onBubblesModified,
      onStickersModified,
      onZoomChange,
    };

    const fitCanvasToView = useCallback(() => {
      const c = fabricRef.current;
      const sc = sceneRef.current;
      const box = containerRef.current;
      if (!c || !sc || !box) return;
      const vw = box.clientWidth || 800;
      const vh = box.clientHeight || 600;
      const padX = 28;
      const padTop = 12;
      // Reserve clean vertical clearance for both CanvasFloatingBar & DirectorTimelineStrip so the manga page NEVER gets covered!
      const padBottom = 112;
      const availH = Math.max(260, vh - padTop - padBottom);
      const cw = sc.canvas_width || 1240;
      const ch = sc.canvas_height || 1754;
      const z = Math.max(0.15, Math.min(1.35, Math.min((vw - padX) / cw, availH / ch)));
      const tx = (vw - cw * z) / 2;
      const ty = Math.max(padTop, padTop + (availH - ch * z) / 2);
      c.setViewportTransform([z, 0, 0, z, tx, ty]);
      c.requestRenderAll();
      callbacksRef.current.onZoomChange(z);
    }, []);

    const setZoomCentered = useCallback((nextZoom: number) => {
      const c = fabricRef.current;
      if (!c) return;
      const clamped = Math.max(0.15, Math.min(4.0, nextZoom));
      const center = new Point((c.getWidth() || 800) / 2, (c.getHeight() || 600) / 2);
      c.zoomToPoint(center, clamped);
      c.requestRenderAll();
      callbacksRef.current.onZoomChange(clamped);
    }, []);

    useImperativeHandle(
      ref,
      () => ({
        zoomIn: () => {
          const c = fabricRef.current;
          if (c) setZoomCentered(c.getZoom() * 1.18);
        },
        zoomOut: () => {
          const c = fabricRef.current;
          if (c) setZoomCentered(c.getZoom() / 1.18);
        },
        zoomFit: fitCanvasToView,
        zoom100: () => setZoomCentered(1.0),
        zoomTo: (scale: number) => setZoomCentered(scale),
        exportPagePngDataUrl: () => {
          const c = fabricRef.current;
          const sc = sceneRef.current;
          if (!c || !sc) return null;
          const prevVpt = [...c.viewportTransform] as [number, number, number, number, number, number];
          const prevActive = c.getActiveObject();
          const hl = highlightObjRef.current;
          const prevHlVis = hl?.visible ?? true;
          c.discardActiveObject();
          if (hl) hl.set('visible', false);
          c.setViewportTransform([1, 0, 0, 1, 0, 0]);
          c.renderAll();
          const dataUrl = c.toDataURL({
            format: 'png',
            left: 0,
            top: 0,
            width: sc.canvas_width || 1240,
            height: sc.canvas_height || 1754,
            multiplier: 1,
          });
          if (hl) hl.set('visible', prevHlVis);
          c.setViewportTransform(prevVpt);
          if (prevActive) c.setActiveObject(prevActive);
          c.renderAll();
          return dataUrl;
        },
      }),
      [fitCanvasToView, setZoomCentered],
    );

    // Initialize Fabric v6 Canvas once
    useEffect(() => {
      const el = canvasElRef.current;
      const container = containerRef.current;
      if (!el || !container) return;

      const c = new Canvas(el, {
        width: container.clientWidth || 900,
        height: container.clientHeight || 700,
        selection: false,
        preserveObjectStacking: true,
        renderOnAddRemove: false,
        stopContextMenu: true,
      });
      fabricRef.current = c;

      // Wheel zoom around cursor
      c.on('mouse:wheel', (opt: TPointerEventInfo<WheelEvent>) => {
        const e = opt.e;
        e.preventDefault();
        e.stopPropagation();
        const factor = e.deltaY < 0 ? 1.1 : 0.91;
        const next = Math.max(0.15, Math.min(4.0, c.getZoom() * factor));
        c.zoomToPoint(new Point(e.offsetX, e.offsetY), next);
        c.requestRenderAll();
        callbacksRef.current.onZoomChange(next);
      });

      // Pan & selection handling
      c.on('mouse:down', (opt) => {
        const e = opt.e as MouseEvent;
        if (activeToolRef.current === 'pan' || spaceHeldRef.current || e.button === 1) {
          isPanningRef.current = true;
          panLastRef.current = { x: e.clientX, y: e.clientY };
          c.defaultCursor = 'grabbing';
          setStageCursor('grabbing');
          c.selection = false;
          return;
        }
        const target = opt.target as TaggedFabricObject | undefined;
        if (target?.mfRole === 'bubble' && target.mfBubbleId) {
          callbacksRef.current.onSelectSticker?.(null);
          callbacksRef.current.onSelectBubble(target.mfBubbleId);
        } else if (target?.mfRole === 'sticker' && target.mfStickerId) {
          callbacksRef.current.onSelectBubble(null);
          callbacksRef.current.onSelectSticker?.(target.mfStickerId);
        } else if (target?.mfRole === 'panel' && target.mfPanelId) {
          callbacksRef.current.onSelectBubble(null);
          callbacksRef.current.onSelectSticker?.(null);
          callbacksRef.current.onSelectPanel(target.mfPanelId);
        } else if (!target || target.mfRole === 'paper') {
          callbacksRef.current.onSelectBubble(null);
          callbacksRef.current.onSelectSticker?.(null);
        }
      });

      c.on('mouse:move', (opt) => {
        if (!isPanningRef.current) return;
        const e = opt.e as MouseEvent;
        const dx = e.clientX - panLastRef.current.x;
        const dy = e.clientY - panLastRef.current.y;
        panLastRef.current = { x: e.clientX, y: e.clientY };
        const vpt = c.viewportTransform;
        vpt[4] += dx;
        vpt[5] += dy;
        c.setViewportTransform(vpt);
        c.requestRenderAll();
      });

      c.on('mouse:up', () => {
        if (isPanningRef.current) {
          isPanningRef.current = false;
          const nextCur = activeToolRef.current === 'pan' || spaceHeldRef.current ? 'grab' : 'default';
          c.defaultCursor = nextCur;
          setStageCursor(nextCur);
        }
      });

      // Double-click bubble -> inline CJK-friendly text editing overlay
      c.on('mouse:dblclick', (opt) => {
        const target = opt.target as TaggedFabricObject | undefined;
        const sc = sceneRef.current;
        if (!sc || target?.mfRole !== 'bubble' || !target.mfBubbleId) return;
        const b = sc.bubbles.find((item) => item.id === target.mfBubbleId);
        if (!b) return;
        const vpt = c.viewportTransform;
        const z = c.getZoom();
        const screenW = Math.max(96, b.width * z);
        const screenH = Math.max(64, b.height * z);
        const cx = b.x * vpt[0] + vpt[4];
        const cy = b.y * vpt[3] + vpt[5];
        setInlineEdit({
          bubbleId: b.id,
          text: b.text,
          orientation: b.orientation,
          left: cx - screenW / 2,
          top: cy - screenH / 2,
          width: screenW,
          height: screenH,
          fontSize: Math.max(12, Math.round(b.font_size * z)),
          fontFamily: resolveCanvasFontFamily(b.font_family, fontsRef.current),
          inverted: b.inverted,
        });
      });

      // Bubble or Sticker moved / scaled / rotated -> commit back to scene & Undo stack
      c.on('object:modified', (opt) => {
        const target = opt.target as TaggedFabricObject | undefined;
        const sc = sceneRef.current;
        if (!sc || !target) return;

        if (target.mfRole === 'sticker' && target.mfStickerId) {
          const sid = target.mfStickerId;
          const nextStickers = (sc.stickers || []).map((st) => {
            if (st.id !== sid) return st;
            const avgScale = ((target.scaleX || 1) + (target.scaleY || 1)) / 2;
            const nextSize = Math.max(24, Math.min(240, Math.round(avgScale * 36)));
            return {
              ...st,
              x: Math.round((target.left || st.x) * 100) / 100,
              y: Math.round((target.top || st.y) * 100) / 100,
              size: nextSize,
              rotation: Math.round((target.angle || 0) * 10) / 10,
            };
          });
          callbacksRef.current.onStickersModified?.(nextStickers, '调整情绪贴纸位置/尺寸');
          return;
        }

        if (target.mfRole !== 'bubble' || !target.mfBubbleId) return;
        const bid = target.mfBubbleId;
        const nextBubbles = sc.bubbles.map((b) => {
          if (b.id !== bid) return b;
          const nextW = Math.max(56, Math.round((b.width || 140) * (target.scaleX || 1)));
          const nextH = Math.max(44, Math.round((b.height || 100) * (target.scaleY || 1)));
          const nx = Math.round((target.left || b.x) * 100) / 100;
          const ny = Math.round((target.top || b.y) * 100) / 100;
          const panel = sc.panels.find((p) => p.id === b.panel_id) ?? sc.panels[0];
          let pos = b.pos;
          if (panel) {
            const [rx, ry, rw, rh] = panel.rect;
            pos = [
              Math.round(Math.max(0.02, Math.min(0.98, (nx - rx) / Math.max(1, rw))) * 10000) / 10000,
              Math.round(Math.max(0.02, Math.min(0.98, (ny - ry) / Math.max(1, rh))) * 10000) / 10000,
            ];
          }
          return {
            ...b,
            x: nx,
            y: ny,
            width: nextW,
            height: nextH,
            rotation: Math.round((target.angle || 0) * 10) / 10,
            pos,
          };
        });
        callbacksRef.current.onBubblesModified(nextBubbles, '调整气泡位置/尺寸');
      });

      const applyPanCursor = (cursorMode: 'grab' | 'grabbing' | 'default') => {
        c.defaultCursor = cursorMode;
        c.hoverCursor = cursorMode === 'default' ? 'move' : cursorMode;
        c.forEachObject((obj) => {
          const t = obj as TaggedFabricObject;
          if (cursorMode !== 'default') {
            obj.set('hoverCursor', cursorMode);
          } else if (t.mfRole === 'panel') {
            obj.set('hoverCursor', 'pointer');
          } else if (t.mfRole === 'paper') {
            obj.set('hoverCursor', 'default');
          } else if (t.mfRole === 'bubble') {
            obj.set('hoverCursor', 'move');
          }
        });
        c.setCursor(cursorMode);
        setStageCursor(cursorMode);
      };

      const onKeyDown = (e: KeyboardEvent) => {
        if (modalsOpenRef.current) return;
        if (e.code === 'Space' && !['INPUT', 'TEXTAREA', 'SELECT'].includes((e.target as HTMLElement)?.tagName)) {
          e.preventDefault();
          spaceHeldRef.current = true;
          applyPanCursor(isPanningRef.current ? 'grabbing' : 'grab');
        }
      };
      const onKeyUp = (e: KeyboardEvent) => {
        if (e.code === 'Space') {
          spaceHeldRef.current = false;
          applyPanCursor(activeToolRef.current === 'pan' ? 'grab' : 'default');
        }
      };
      window.addEventListener('keydown', onKeyDown);
      window.addEventListener('keyup', onKeyUp);

      let lastW = container.clientWidth;
      let lastH = container.clientHeight;
      const ro = new ResizeObserver(() => {
        if (!containerRef.current || !fabricRef.current) return;
        const w = containerRef.current.clientWidth;
        const h = containerRef.current.clientHeight;
        if (w <= 0 || h <= 0) return;
        const dimsChanged = Math.abs(w - lastW) > 6 || Math.abs(h - lastH) > 6;
        lastW = w;
        lastH = h;
        // Adjust dimensions & viewport synchronously in one frame so there is ZERO white/gray resize flash (BB-UX-R1-12)!
        fabricRef.current.setDimensions({ width: w, height: h });
        if (dimsChanged && sceneRef.current) {
          fitCanvasToView();
        } else {
          fabricRef.current.renderAll();
        }
      });
      ro.observe(container);

      return () => {
        window.removeEventListener('keydown', onKeyDown);
        window.removeEventListener('keyup', onKeyUp);
        ro.disconnect();
        c.dispose();
        fabricRef.current = null;
      };
    }, [fitCanvasToView]);

    // Update cursor when tool switches
    useEffect(() => {
      const c = fabricRef.current;
      if (!c) return;
      const nextCur = activeTool === 'pan' ? 'grab' : 'default';
      c.defaultCursor = nextCur;
      setStageCursor(nextCur);
      c.forEachObject((obj) => {
        const tagged = obj as TaggedFabricObject;
        if (tagged.mfRole === 'bubble' || tagged.mfRole === 'panel') {
          obj.set('selectable', activeTool !== 'pan');
        }
      });
      c.requestRenderAll();
    }, [activeTool]);

    // Focus & select inline editor STRICTLY ONCE on entering edit mode — NEVER on every keystroke! (BB-QA-R1-01)
    useEffect(() => {
      if (inlineEdit?.bubbleId && inlineRef.current) {
        inlineRef.current.focus();
        inlineRef.current.select();
      }
    }, [inlineEdit?.bubbleId]);

    // Update panel highlight polygon IN-PLACE without tearing down Fabric objects (BB-QA-R1-08)
    const syncPanelHighlightInPlace = useCallback((panelId: string | null) => {
      const c = fabricRef.current;
      if (!c) return;
      if (highlightObjRef.current) {
        c.remove(highlightObjRef.current);
        highlightObjRef.current = null;
      }
      if (!panelId) {
        c.requestRenderAll();
        return;
      }
      const geom = panelGeomMapRef.current.get(panelId);
      if (!geom) return;
      const hl = new Polygon(geom.relPts, {
        left: geom.minX,
        top: geom.minY,
        fill: 'rgba(99, 102, 241, 0.05)',
        stroke: '#6366f1',
        strokeWidth: 5,
        strokeDashArray: [14, 8],
        selectable: false,
        evented: false,
      }) as Polygon & TaggedFabricObject;
      hl.mfRole = 'panel-highlight';
      // Insert highlight directly below the first bubble so bubbles always stay on top
      const objs = c.getObjects();
      const firstBubbleIdx = objs.findIndex((o) => (o as TaggedFabricObject).mfRole === 'bubble');
      if (firstBubbleIdx >= 0) {
        c.insertAt(firstBubbleIdx, hl);
      } else {
        c.add(hl);
      }
      highlightObjRef.current = hl;
      c.requestRenderAll();
    }, []);

    useEffect(() => {
      syncPanelHighlightInPlace(selectedPanelId);
    }, [selectedPanelId, syncPanelHighlightInPlace]);

    // Sync selected bubble active highlight IN-PLACE without destroying active drag gesture! (BB-QA-R1-08)
    useEffect(() => {
      const c = fabricRef.current;
      if (!c) return;
      const curActive = c.getActiveObject() as TaggedFabricObject | undefined;
      if (!selectedBubbleId) {
        if (curActive?.mfRole === 'bubble') {
          c.discardActiveObject();
          c.requestRenderAll();
        }
        return;
      }
      if (curActive?.mfRole === 'bubble' && curActive.mfBubbleId === selectedBubbleId) {
        return;
      }
      const match = c.getObjects().find((o) => {
        const t = o as TaggedFabricObject;
        return t.mfRole === 'bubble' && t.mfBubbleId === selectedBubbleId;
      });
      if (match) {
        c.setActiveObject(match);
        c.requestRenderAll();
      }
    }, [selectedBubbleId]);

    // Render scene into Fabric v6 Canvas ONLY when scene data / artwork overrides / theme change
    useEffect(() => {
      const c = fabricRef.current;
      if (!c) return;
      const seq = ++renderSeqRef.current;

      if (!scene) {
        c.clear();
        panelGeomMapRef.current.clear();
        highlightObjRef.current = null;
        c.requestRenderAll();
        return;
      }

      const loadHtmlImage = (src: string): Promise<HTMLImageElement | null> => {
        const cached = imgCacheRef.current.get(src);
        if (cached && cached.complete && cached.naturalWidth > 0) {
          return Promise.resolve(cached);
        }
        return new Promise((resolve) => {
          const im = new Image();
          im.crossOrigin = 'anonymous';
          im.onload = () => {
            imgCacheRef.current.set(src, im);
            resolve(im);
          };
          im.onerror = () => resolve(null);
          im.src = src;
        });
      };

      const renderScene = async () => {
        const cw = scene.canvas_width || 1240;
        const ch = scene.canvas_height || 1754;
        const borderWidth = typeof scene.border_width === 'number' ? scene.border_width : 4;
        const mood = scene.page_mood || 'present';
        const paperFill =
          mood === 'flashback' ? '#181a20' : mood === 'time_bridge' ? '#1d1a16' : '#ffffff';
        const frameStroke =
          mood === 'flashback' ? '#f1f5f9' : mood === 'time_bridge' ? '#e2cfa0' : '#111111';
        const emptyPanelFill =
          mood === 'flashback' ? '#232732' : mood === 'time_bridge' ? '#2b261f' : '#f1f5f9';

        // Preload panel images in parallel (cached HTMLImageElement avoids blink on bubble edits!)
        const loadedImages = new Map<string, FabricImage>();
        await Promise.all(
          scene.panels.map(async (panel: ScenePanel) => {
            const src = panelImageOverrides[panel.id] || panel.image_url;
            if (!src) return;
            const htmlImg = await loadHtmlImage(src);
            if (htmlImg) {
              loadedImages.set(panel.id, new FabricImage(htmlImg));
            }
          }),
        );

        if (seq !== renderSeqRef.current || !fabricRef.current) return;

        c.clear();
        panelGeomMapRef.current.clear();
        highlightObjRef.current = null;

        // 1. Manga Paper backdrop reflecting live Page Mood + Volumetric Museum Elevation Shadow & 1px Optical Rim
        const paper = new Rect({
          left: 0,
          top: 0,
          width: cw,
          height: ch,
          fill: paperFill,
          stroke:
            theme === 'light' && mood === 'present'
              ? 'rgba(15, 23, 42, 0.11)'
              : theme === 'dark'
                ? 'rgba(255, 255, 255, 0.14)'
                : undefined,
          strokeWidth: 1.5,
          selectable: false,
          evented: true,
          hoverCursor: 'default',
          shadow: new Shadow({
            color: theme === 'dark' ? 'rgba(0,0,0,0.68)' : 'rgba(15,23,42,0.18)',
            blur: theme === 'dark' ? 56 : 40,
            offsetX: 0,
            offsetY: theme === 'dark' ? 18 : 14,
          }),
        }) as Rect & TaggedFabricObject;
        paper.mfRole = 'paper';
        c.add(paper);

        // 2. Panels + Clipped Artwork (True Diagonal/Trapezoid Polygon ClipPaths!) + Procedural FX + Frame Borders
        for (const panel of scene.panels) {
          const [rx, ry, rw, rh] = panel.rect;
          const pts =
            panel.polygon && panel.polygon.length >= 3
              ? panel.polygon.map(([x, y]) => ({ x, y }))
              : panel.polygon_norm && panel.polygon_norm.length >= 3
                ? panel.polygon_norm.map(([nx, ny]) => ({ x: nx * cw, y: ny * ch }))
                : [
                    { x: rx, y: ry },
                    { x: rx + rw, y: ry },
                    { x: rx + rw, y: ry + rh },
                    { x: rx, y: ry + rh },
                  ];

          const minX = Math.min(...pts.map((p) => p.x));
          const minY = Math.min(...pts.map((p) => p.y));
          const maxX = Math.max(...pts.map((p) => p.x));
          const maxY = Math.max(...pts.map((p) => p.y));
          const polyW = Math.max(1, maxX - minX);
          const polyH = Math.max(1, maxY - minY);
          const relPts = pts.map((p) => ({ x: p.x - minX, y: p.y - minY }));
          panelGeomMapRef.current.set(panel.id, { relPts, minX, minY });

          const hasImg = loadedImages.has(panel.id);
          const panelPoly = new Polygon(relPts, {
            left: minX,
            top: minY,
            fill: hasImg ? 'rgba(255,255,255,0.01)' : emptyPanelFill,
            strokeWidth: 0,
            selectable: activeToolRef.current !== 'pan',
            lockMovementX: true,
            lockMovementY: true,
            lockScalingX: true,
            lockScalingY: true,
            lockRotation: true,
            hasControls: false,
            hasBorders: false,
            hoverCursor: 'pointer',
          }) as Polygon & TaggedFabricObject;
          panelPoly.mfRole = 'panel';
          panelPoly.mfPanelId = panel.id;
          panelPoly.mfGenParams = panel.generation_params;
          c.add(panelPoly);

          if (hasImg) {
            const img = loadedImages.get(panel.id)!;
            const imgW = img.width || 1024;
            const imgH = img.height || 1024;
            const scale = Math.max(polyW / Math.max(1, imgW), polyH / Math.max(1, imgH)) * 1.015;
            const dispW = imgW * scale;
            const dispH = imgH * scale;

            const clipPoly = new Polygon(relPts, {
              left: minX,
              top: minY,
              absolutePositioned: true,
            });

            img.set({
              left: minX + (polyW - dispW) / 2,
              top: minY + (polyH - dispH) / 2,
              scaleX: scale,
              scaleY: scale,
              clipPath: clipPoly,
              selectable: activeToolRef.current !== 'pan',
              lockMovementX: true,
              lockMovementY: true,
              lockScalingX: true,
              lockScalingY: true,
              lockRotation: true,
              hasControls: false,
              hasBorders: false,
              hoverCursor: 'pointer',
            });
            const taggedImg = img as FabricImage & TaggedFabricObject;
            taggedImg.mfRole = 'panel';
            taggedImg.mfPanelId = panel.id;
            taggedImg.mfGenParams = panel.generation_params;
            c.add(img);
          } else {
            const placeholderLabel = new FabricText(`#${panel.index_in_page} ${panel.id}`, {
              left: minX + polyW / 2,
              top: minY + polyH / 2,
              originX: 'center',
              originY: 'center',
              fontSize: 22,
              fontFamily: '"JetBrains Mono", monospace',
              fill: '#64748b',
              selectable: false,
              evented: false,
            });
            c.add(placeholderLabel);
          }

          // 2b. Procedural Panel FX Overlays (focus_lines / speed_lines / screentone_vignette / flash_burst)
          if (Array.isArray(panel.fx_layers) && panel.fx_layers.length > 0) {
            for (const fx of panel.fx_layers) {
              const fxClip = new Polygon(relPts, {
                left: minX,
                top: minY,
                absolutePositioned: true,
              });
              const fxGrp = buildPanelFxGroup(panel, fx, fxClip);
              if (fxGrp) c.add(fxGrp);
            }
          }

          const isBleed = Boolean(panel.bleed || scene.panel_bleed_map?.[panel.id]);
          if (!isBleed && borderWidth > 0) {
            const borderPoly = new Polygon(relPts, {
              left: minX,
              top: minY,
              fill: 'transparent',
              stroke: frameStroke,
              strokeWidth: borderWidth,
              selectable: false,
              evented: false,
            }) as Polygon & TaggedFabricObject;
            borderPoly.mfRole = 'panel-border';
            c.add(borderPoly);
          }

          // Highlight source panel during 2-click Panel Swap mode
          if (swapSourcePanelId && swapSourcePanelId === panel.id) {
            const swapRing = new Polygon(relPts, {
              left: minX,
              top: minY,
              fill: 'rgba(245, 158, 11, 0.14)',
              stroke: '#f59e0b',
              strokeWidth: 7,
              strokeDashArray: [16, 10],
              selectable: false,
              evented: false,
            });
            c.add(swapRing);
          }
        }

        // 3a. Vector Emotion Stickers (below speech bubbles, freely draggable & scalable!)
        for (const sticker of scene.stickers || []) {
          const stGrp = buildStickerGroup(sticker);
          if (activeToolRef.current === 'pan') {
            stGrp.set('selectable', false);
          }
          c.add(stGrp);
          if (selectedStickerId && sticker.id === selectedStickerId) {
            c.setActiveObject(stGrp);
          }
        }

        // 3b. Vector Manga Bubbles + Expressive SFX Art Typography + True Vertical CJK / Horizontal Text
        let activeBubbleObj: Group | null = null;
        for (const bubble of scene.bubbles) {
          const grp = buildBubbleGroup(bubble, fonts, sfxStyles);
          if (activeToolRef.current === 'pan') {
            grp.set('selectable', false);
          }
          c.add(grp);
          if (bubble.id === selectedBubbleIdRef.current) {
            activeBubbleObj = grp;
          }
        }

        // Apply active panel highlight below bubbles
        syncPanelHighlightInPlace(selectedPanelIdRef.current);

        if (activeBubbleObj) {
          c.setActiveObject(activeBubbleObj);
        }

        const pageKey = `${scene.project_id}:${scene.page}`;
        if (hasAutoFittedPageKeyRef.current !== pageKey) {
          hasAutoFittedPageKeyRef.current = pageKey;
          fitCanvasToView();
        } else {
          c.requestRenderAll();
        }
      };

      void renderScene();
    }, [scene, panelImageOverrides, theme, fonts, fontsRevision, sfxStyles, swapSourcePanelId, selectedStickerId, fitCanvasToView, syncPanelHighlightInPlace]);

    const commitInlineEdit = () => {
      if (!inlineEdit || !scene) {
        setInlineEdit(null);
        return;
      }
      const nextText = inlineEdit.text;
      const changed = scene.bubbles.some((b) => b.id === inlineEdit.bubbleId && b.text !== nextText);
      if (changed) {
        const nextBubbles = scene.bubbles.map((b) =>
          b.id === inlineEdit.bubbleId ? { ...b, text: nextText } : b,
        );
        onBubblesModified(nextBubbles, '编辑气泡文字');
      }
      setInlineEdit(null);
    };

    const stageGlideRef = useRef<HTMLDivElement | null>(null);
    const prevPageInfoRef = useRef<{ key: string; page: number }>({ key: '', page: 0 });
    const currentPageKey = scene ? `${scene.project_id}:${scene.page}` : '';
    const [hoverAurora, setHoverAurora] = useState<[string, string, string] | null>(null);

    // Direction-aware 2100 spring page-glide via WAAPI without ever remounting the Fabric <canvas> node!
    useEffect(() => {
      if (!currentPageKey || currentPageKey === prevPageInfoRef.current.key) {
        prevPageInfoRef.current = { key: currentPageKey, page: scene?.page || 0 };
        return;
      }
      const prevPg = prevPageInfoRef.current.page;
      const nextPg = scene?.page || 0;
      const dx = prevPg > 0 && nextPg !== prevPg ? (nextPg > prevPg ? 18 : -18) : 0;
      prevPageInfoRef.current = { key: currentPageKey, page: nextPg };
      const el = stageGlideRef.current;
      if (!el || typeof el.animate !== 'function') return;
      if (window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;
      el.animate(
        [
          { opacity: 0.72, transform: `translate3d(${dx}px, ${dx === 0 ? 8 : 0}px, 0) scale(0.992)` },
          { opacity: 1, transform: 'translate3d(0, 0, 0) scale(1)' },
        ],
        { duration: 280, easing: 'cubic-bezier(0.22, 1, 0.36, 1)' },
      );
    }, [currentPageKey, scene?.page]);

    const ambientSampleUrl =
      scene?.panels?.find((p) => Boolean(panelImageOverrides[p.id] || p.image_url))
        ? panelImageOverrides[scene.panels.find((p) => Boolean(panelImageOverrides[p.id] || p.image_url))!.id] ||
          scene.panels.find((p) => Boolean(panelImageOverrides[p.id] || p.image_url))!.image_url
        : null;

    const STARTER_CARD_ART: Record<string, string> = {
  starter_healing_scifi: '/art/starter_rain_tram.webp',
  starter_campus_youth: '/art/starter_summer_rooftop.webp',
  starter_mystery_fantasy: '/art/starter_clocktower_mystery.webp',
};

const STARTER_AURORAS: Record<string, [string, string, string]> = {
      starter_healing_scifi: ['245, 158, 11', '236, 72, 153', '99, 102, 241'],
      starter_campus_youth: ['14, 165, 233', '99, 102, 241', '56, 189, 248'],
      starter_mystery_clocktower: ['139, 92, 246', '99, 102, 241', '236, 72, 153'],
    };

    return (
      <div
        ref={containerRef}
        data-testid="manga-canvas-stage"
        style={{ cursor: stageCursor }}
        className="relative flex-1 min-w-0 h-full overflow-hidden studio-dot-grid"
      >
        {/* Project 2100 Adaptive Artwork-Sampling Ambient Cinema Halo + Spatial Horizon Grid + Quantum Light Filaments */}
        <AmbientBackdrop
          imageUrl={ambientSampleUrl}
          theme={theme}
          variant="canvas"
          overridePalette={!scene ? hoverAurora : null}
        />
        <QuantumCanvasField theme={theme} density="balanced" />

        <div ref={stageGlideRef} className="relative z-[1] w-full h-full">
          <canvas ref={canvasElRef} className="block w-full h-full" />
        </div>

        {/* 2-Click Panel Swap Floating Instruction Banner */}
        {swapSourcePanelId !== null && scene && (
          <div
            data-testid="canvas-swap-banner"
            className="absolute top-3 left-1/2 -translate-x-1/2 z-30 px-3.5 py-1.5 rounded-full bg-amber-600 text-white text-xs font-semibold shadow-float flex items-center gap-2 whitespace-nowrap"
          >
            <ArrowLeftRight className="w-3.5 h-3.5 shrink-0" />
            <span>
              {swapSourcePanelId
                ? `已选画格 ${swapSourcePanelId}，请点击另一画格完成互换`
                : '互换画格模式：请先点击第 1 个画格'}
            </span>
            {onCancelSwapMode && (
              <button
                type="button"
                onClick={onCancelSwapMode}
                className="w-5 h-5 rounded-full bg-black/25 hover:bg-black/40 flex items-center justify-center"
                title="退出互换模式 (Esc)"
              >
                <X className="w-3 h-3" />
              </button>
            )}
          </div>
        )}

        {/* Project 2100 Panoramic 2-Column Spatial Studio Launchpad (Holographic 3D Tankobon + Live Hover-Aurora Starter Deck) */}
        {!scene && (
          <div className="absolute inset-0 z-10 flex items-center justify-center pointer-events-none p-3 overflow-y-auto">
            <div className="relative overflow-hidden pointer-events-auto max-w-[1060px] w-full rounded-3xl spatial-modal-sheet border border-studio-borderStrong p-4 lg:p-5 my-auto shrink-0 flex flex-col lg:flex-row items-center gap-6 lg:gap-7">
              {/* Subtle Custom Studio Atmospheric Art Backdrop */}
              <img
                src="/art/empty_studio_hero.webp"
                alt=""
                aria-hidden="true"
                className="pointer-events-none select-none absolute inset-0 w-full h-full object-cover object-center opacity-[0.12] dark:opacity-[0.18] mix-blend-luminosity"
              />
              <div
                aria-hidden="true"
                className="pointer-events-none absolute inset-0 bg-gradient-to-r from-[var(--mf-panel)]/90 via-[var(--mf-panel)]/82 to-[var(--mf-panel)]/92"
              />
              {/* Left 3D Floating Holographic Manga Tankobon Showcase */}
              <div className="relative z-10 hidden lg:flex flex-col items-center justify-center shrink-0 lg:w-[clamp(160px,16vw,224px)] py-1">
                <HolographicBookShowcase
                  coverUrl={recentProject?.cover_url || recentProject?.thumb_url || null}
                  title={recentProject?.title || '星港暮色 2100'}
                  subtitle={
                    recentProject
                      ? `点击直达画布 · ${recentProject.pages_count || 0} 页连载`
                      : '2100 商业漫改典藏样册'
                  }
                  pageCount={recentProject?.pages_count || 24}
                  livingCount={
                    typeof recentProject?.living_panels_count === 'number'
                      ? recentProject.living_panels_count
                      : recentProject
                        ? Math.max(1, Math.min(24, recentProject.pages_count || 1))
                        : 8
                  }
                  accentColor={hoverAurora ? `rgb(${hoverAurora[0]})` : '#6366f1'}
                  badge={recentProject ? '最近作品' : '2100 EDITION'}
                  size="md"
                  theme={theme}
                  onOpen={() => {
                    if (recentProject && onOpenRecentProject) {
                      onOpenRecentProject(recentProject.id);
                    } else {
                      onOpenWizard();
                    }
                  }}
                />
              </div>

              {/* Right Editorial Hero + Quick Command Pill + 3D Starter Deck */}
              <div className="relative z-10 flex-1 min-w-0 space-y-3 text-left w-full">
              <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-3 flex-wrap text-left">
                <div className="flex items-center gap-3.5">
                  <div className="w-12 h-12 rounded-2xl bg-gradient-to-br from-indigo-500 via-violet-600 to-fuchsia-600 flex items-center justify-center shadow-lg shadow-indigo-500/35 ring-1 ring-white/25 shrink-0">
                    <Sparkles className="w-6 h-6 text-white" />
                  </div>
                  <div>
                    <div className="flex items-center gap-2 flex-wrap">
                      <h2 className="text-lg font-bold tracking-tight text-studio-text">
                        MangaFlowStudio
                      </h2>
                      <span className="px-2 py-0.5 rounded-full studio-badge-indigo text-[10px] font-bold tracking-wide">
                        2100
                      </span>
                    </div>
                    <p className="text-[13px] text-studio-secondary mt-0.5">
                      输入小说或导入原漫，一键创作商业漫画与动态漫画
                    </p>
                  </div>
                </div>

                {/* Clickable Inline ⌘K Command Deck Pill */}
                <button
                  type="button"
                  data-testid="welcome-cmdk-pill"
                  onClick={() => window.dispatchEvent(new KeyboardEvent('keydown', { key: 'k', ctrlKey: true }))}
                  className="h-9 px-3.5 rounded-full bg-studio-surface/85 hover:bg-studio-hover border border-indigo-500/35 hover:border-indigo-400/70 text-[13px] text-studio-secondary hover:text-studio-text flex items-center gap-2 shrink-0 transition active:scale-[0.97]"
                >
                  <Sparkles className="w-3.5 h-3.5 studio-accent-text" />
                  <span>空间指令台</span>
                  <span className="spatial-kbd">Ctrl+K</span>
                </button>
              </div>

              <ul data-testid="launchpad-capabilities" aria-label="工作台功能"
                className="flex items-center gap-x-4 gap-y-1 flex-wrap text-[13px] leading-5 text-studio-secondary cursor-default">
                {['小说一键成漫', '原作草稿全彩重绘', '动态漫画 MP4 与 AI 配音'].map((feature) => (
                  <li key={feature} className="flex items-center gap-1.5">
                    <span aria-hidden="true" className="w-1.5 h-1.5 rounded-full bg-indigo-400" />
                    {feature}
                  </li>
                ))}
              </ul>

              {/* 3 Collectible 3D Tilt Starter Sample Story Cards with Live Full-Viewport Hover-Aurora */}
              <div
                data-testid="welcome-starter-stories"
                className="grid grid-cols-1 sm:grid-cols-3 gap-3.5 text-left p-0.5"
              >
                {(starterStories.length > 0 ? starterStories : BUILTIN_STARTER_STORIES)
                  .slice(0, 3)
                  .map((st, idx) => (
                    <button
                      key={st.id}
                      type="button"
                      data-glow-card=""
                      data-tilt-card=""
                      data-testid={`welcome-starter-card-${st.id}`}
                      onMouseEnter={() => {
                        const pal =
                          STARTER_AURORAS[st.id] ||
                          (idx === 0
                            ? ['245, 158, 11', '236, 72, 153', '99, 102, 241']
                            : idx === 1
                              ? ['14, 165, 233', '99, 102, 241', '56, 189, 248']
                              : ['139, 92, 246', '99, 102, 241', '236, 72, 153']);
                        setHoverAurora(pal);
                      }}
                      onMouseLeave={() => setHoverAurora(null)}
                      onClick={() =>
                        onSelectStarterStory ? onSelectStarterStory(st) : onOpenWizard()
                      }
                      className="group relative rounded-2xl border border-studio-border bg-studio-surface/80 hover:bg-studio-surface hover:border-indigo-500/70 overflow-hidden flex flex-col text-left active:scale-[0.98]"
                    >
                      <div aria-hidden="true" className="tilt-foil" />
                      <div
                        className="h-[84px] px-3 py-2.5 flex flex-col justify-between relative overflow-hidden"
                        style={{
                          background: `linear-gradient(125deg, ${st.cover_gradient[0]} 0%, ${st.cover_gradient[1]} 100%)`,
                        }}
                      >
                        {(STARTER_CARD_ART[st.id] || Object.values(STARTER_CARD_ART)[idx % 3]) && (
                          <img
                            src={STARTER_CARD_ART[st.id] || Object.values(STARTER_CARD_ART)[idx % 3]}
                            alt={st.title}
                            loading="lazy"
                            draggable={false}
                            className="absolute inset-0 w-full h-full object-cover transition-transform duration-500 ease-out group-hover:scale-105"
                          />
                        )}
                        <div className="absolute inset-0 bg-gradient-to-t from-black/80 via-black/30 to-black/20" />
                        <div className="flex items-center justify-between relative z-10">
                          <span className="px-2 py-0.5 rounded-full bg-black/50 text-white text-[12px] font-semibold backdrop-blur-sm border border-white/15">
                            {st.genre}
                          </span>
                          <Sparkles className="w-3.5 h-3.5 text-white/90 group-hover:scale-115 transition" />
                        </div>
                        <div className="relative z-10 text-[14px] leading-5 font-bold text-white drop-shadow-sm">
                          {st.title}
                        </div>
                      </div>
                      <div className="p-2.5 space-y-1 flex-1 flex flex-col">
                        <p className="text-[13px] leading-5 text-studio-secondary">
                          {st.preview_hook}
                        </p>
                        <div className="mt-auto pt-1.5 text-[13px] font-semibold studio-accent-text flex items-center gap-1">
                          <span>用此故事试做</span>
                          <span className="group-hover:translate-x-0.5 transition-transform">→</span>
                        </div>
                      </div>
                    </button>
                  ))}
              </div>

              <div className="pt-1 flex items-center justify-center gap-2 flex-wrap">
                <button
                  type="button"
                  data-testid="empty-hero-generate-btn"
                  onClick={onOpenWizard}
                  className="min-h-[40px] px-4 rounded-xl bg-gradient-to-r from-indigo-600 to-violet-600 hover:from-indigo-500 hover:to-violet-500 text-white text-[14px] font-semibold flex items-center gap-1.5 spatial-cta-energy"
                >
                  <Sparkles className="w-3.5 h-3.5" />
                  <span>立即开始创作</span>
                </button>
                {onOpenGuidedPipeline && (
                  <button
                    type="button"
                    data-testid="empty-hero-guided-btn"
                    onClick={onOpenGuidedPipeline}
                    className="min-h-[40px] px-3.5 rounded-lg studio-soft-indigo-btn text-[14px] font-semibold flex items-center gap-1.5 transition"
                  >
                    <GitBranch className="w-3.5 h-3.5" />
                    <span>进入 5 步创作引导</span>
                  </button>
                )}
                {onStartSpotlightTour && (
                  <button
                    type="button"
                    data-testid="welcome-start-tour-btn"
                    onClick={onStartSpotlightTour}
                    className="min-h-[40px] px-3 rounded-lg bg-studio-surface hover:bg-studio-hover border border-studio-border text-[14px] font-medium text-studio-text flex items-center gap-1.5 transition"
                  >
                    <Compass className="w-3.5 h-3.5 studio-emerald-text" />
                    <span>4 步功能导览</span>
                  </button>
                )}
              </div>
              <div className="text-[12px] text-studio-secondary flex items-center justify-start gap-4 pt-0.5 flex-wrap">
                <span className="inline-flex items-center gap-1">
                  <FolderOpen className="w-3 h-3" /> 左上角可随时切换已有工程
                </span>
                <span className="inline-flex items-center gap-1">
                  <ShieldCheck className="w-3 h-3 text-emerald-500" /> 按 G 看全书墙 · 按 R 开人设板 · 按 ? 看快捷键
                </span>
              </div>

              {projects.filter((p) => p.pages_count > 0).length > 1 && onOpenRecentProject && (
                <div className="pt-2 border-t border-studio-border/60">
                  <ProjectGalleryDeck
                    projects={projects.filter((p) => p.pages_count > 0)}
                    onOpenProject={onOpenRecentProject}
                    maxItems={4}
                    layout="shelf"
                    heading="最近创作书架"
                    theme={theme}
                  />
                </div>
              )}
              </div>
            </div>
          </div>
        )}

        {/* Double-click inline CJK text editor overlay (BB-QA-R1-01 + BB-UX-R1-02: high-contrast ink, zero select-all overwrite, Escape commits!) */}
        {inlineEdit && (
          <textarea
            ref={inlineRef}
            data-testid="inline-bubble-editor"
            value={inlineEdit.text}
            onChange={(e) => {
              const val = e.target.value;
              setInlineEdit((prev) => (prev ? { ...prev, text: val } : null));
            }}
            onBlur={commitInlineEdit}
            onKeyDown={(e) => {
              e.stopPropagation();
              if (e.key === 'Escape') {
                e.preventDefault();
                commitInlineEdit();
              } else if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) {
                e.preventDefault();
                commitInlineEdit();
              }
            }}
            style={{
              position: 'absolute',
              left: `${inlineEdit.left}px`,
              top: `${inlineEdit.top}px`,
              width: `${Math.max(112, inlineEdit.width)}px`,
              height: `${Math.max(76, inlineEdit.height)}px`,
              fontSize: `${inlineEdit.fontSize}px`,
              fontFamily: inlineEdit.fontFamily,
              writingMode: inlineEdit.orientation === 'vertical' ? 'vertical-rl' : 'horizontal-tb',
              backgroundColor: inlineEdit.inverted ? '#111111' : '#ffffff',
              color: inlineEdit.inverted ? '#ffffff' : '#111111',
              WebkitTextFillColor: inlineEdit.inverted ? '#ffffff' : '#111111',
              caretColor: inlineEdit.inverted ? '#ffffff' : '#111111',
            }}
            className="z-30 p-2 rounded-lg border-2 border-indigo-500 shadow-lg outline-none resize-none text-center font-serif leading-tight"
          />
        )}
      </div>
    );
  },
);

MangaCanvas.displayName = 'MangaCanvas';
