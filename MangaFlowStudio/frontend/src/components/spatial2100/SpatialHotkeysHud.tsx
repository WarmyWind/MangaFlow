import React, { useEffect, useMemo, useRef, useState } from 'react';
import { BookOpen, Compass, Keyboard, Layers, Sparkles, X } from 'lucide-react';
import type { ThemeMode } from '../../types/studio';
import { playGlassTick } from './TactileSoundEngine';

export interface HotkeyHudEntry {
  id: string;
  /** Display keycap badges (e.g. `['Ctrl', 'K']` or `['Tab']`). */
  keys: string[];
  /** Normalized keyboard match tokens (lowercase key names like `'k'`, `'ctrl+k'`, `'tab'`, `'arrowleft'`, `' '`). */
  matchTokens: string[];
  label: string;
}

export interface HotkeyHudColumn {
  id: string;
  title: string;
  icon?: React.ReactNode;
  accent?: 'indigo' | 'amber' | 'cyan' | 'emerald';
  items: HotkeyHudEntry[];
}

export interface SpatialHotkeysHudProps {
  /** Controls visibility (default true for inline `'panel'` usage). */
  open?: boolean;
  /** Render as inline frosted matrix (`'panel'`) or standalone modal HUD (`'modal'`). Default `'panel'`. */
  variant?: 'panel' | 'modal';
  /** Close callback (for `'modal'` variant or header close button). */
  onClose?: () => void;
  /** Optional footer slot (e.g., "重新观看新手引导" button). */
  footerSlot?: React.ReactNode;
  /** Optional custom columns overriding the 4 built-in 2100 Studio columns. */
  columns?: HotkeyHudColumn[];
  /** Enable live physical keyboard press highlight + `playGlassTick` feedback (default true). */
  liveKeyHighlight?: boolean;
  /** Optional explicit theme override; auto-detects `data-theme` when omitted. */
  theme?: ThemeMode;
  className?: string;
}

export const DEFAULT_HOTKEY_COLUMNS: HotkeyHudColumn[] = [
  {
    id: 'canvas',
    title: '画布操控',
    accent: 'indigo',
    icon: <Layers className="w-3.5 h-3.5" />,
    items: [
      { id: 'zoom-fit', keys: ['1'], matchTokens: ['1'], label: '自适应画布' },
      { id: 'zoom-100', keys: ['2'], matchTokens: ['2'], label: '100% 原寸预览' },
      { id: 'zoom-150', keys: ['3'], matchTokens: ['3'], label: '精细放大视图' },
      { id: 'pan-space', keys: ['Space'], matchTokens: [' '], label: '按住拖动画布' },
      { id: 'undo', keys: ['Ctrl', 'Z'], matchTokens: ['ctrl+z', 'meta+z'], label: '撤销上一步' },
      { id: 'save', keys: ['Ctrl', 'S'], matchTokens: ['ctrl+s', 'meta+s'], label: '保存当前页' },
    ],
  },
  {
    id: 'director',
    title: '动态格与导演',
    accent: 'amber',
    icon: <Sparkles className="w-3.5 h-3.5" />,
    items: [
      { id: 'living-toggle', keys: ['L'], matchTokens: ['l'], label: '切换当前格动态效果' },
      { id: 'inpaint', keys: ['I'], matchTokens: ['i'], label: '打开涂抹局部精修' },
      { id: 'brush-dec', keys: ['['], matchTokens: ['['], label: '缩小涂抹画笔' },
      { id: 'brush-inc', keys: [']'], matchTokens: [']'], label: '放大涂抹画笔' },
      { id: 'export', keys: ['E'], matchTokens: ['e'], label: '打开成品导出台' },
    ],
  },
  {
    id: 'reader',
    title: '阅读与原漫对照',
    accent: 'cyan',
    icon: <BookOpen className="w-3.5 h-3.5" />,
    items: [
      { id: 'reader-open', keys: ['V'], matchTokens: ['v'], label: '沉浸阅读 / 动态漫画' },
      { id: 'filmstrip', keys: ['G'], matchTokens: ['g'], label: '全本分镜总览墙' },
      { id: 'pinboard', keys: ['R'], matchTokens: ['r'], label: '角色参考钉板' },
      { id: 'page-prev', keys: ['←'], matchTokens: ['arrowleft'], label: '上一页 / 对比左移' },
      { id: 'page-next', keys: ['→'], matchTokens: ['arrowright'], label: '下一页 / 对比右移' },
    ],
  },
  {
    id: 'spatial2100',
    title: '2100 空间模式',
    accent: 'emerald',
    icon: <Compass className="w-3.5 h-3.5" />,
    items: [
      { id: 'cmdk', keys: ['Ctrl', 'K'], matchTokens: ['ctrl+k', 'meta+k'], label: '空间指令舱 (92+ 工具)' },
      { id: 'zen', keys: ['Tab'], matchTokens: ['tab'], label: '禅意专注模式开关' },
      { id: 'hotkeys', keys: ['?'], matchTokens: ['?'], label: '快捷键光学矩阵' },
      { id: 'escape', keys: ['Esc'], matchTokens: ['escape'], label: '关闭当前浮层 / 退出' },
    ],
  },
];

function detectTheme(override?: ThemeMode): ThemeMode {
  if (override) return override;
  if (typeof document === 'undefined') return 'dark';
  return document.documentElement.getAttribute('data-theme') === 'light' ? 'light' : 'dark';
}

function normalizeEventTokens(e: KeyboardEvent): string[] {
  const rawKey = e.key.toLowerCase();
  const tokens: string[] = [rawKey];
  if (e.ctrlKey && rawKey !== 'control') tokens.push(`ctrl+${rawKey}`);
  if (e.metaKey && rawKey !== 'meta') tokens.push(`meta+${rawKey}`);
  if (e.shiftKey && rawKey === '/') tokens.push('?');
  return tokens;
}

/**
 * SpatialHotkeysHud — Year-2100 VisionOS Frosted Glass Keyboard-Shortcut Matrix.
 *
 * 4 clean architectural columns (`画布操控` / `动态格与导演` / `阅读与原漫对照` / `2100 空间模式`)
 * with live physical key-press illumination (`data-pressed="1"`) and tactile `playGlassTick` feedback.
 */
export const SpatialHotkeysHud: React.FC<SpatialHotkeysHudProps> = ({
  open = true,
  variant = 'panel',
  onClose,
  footerSlot,
  columns = DEFAULT_HOTKEY_COLUMNS,
  liveKeyHighlight = true,
  theme,
  className = '',
}) => {
  const [resolvedTheme, setResolvedTheme] = useState<ThemeMode>(() => detectTheme(theme));
  const [pressedIds, setPressedIds] = useState<Record<string, boolean>>({});
  const [lastPressedLabel, setLastPressedLabel] = useState<string | null>(null);
  const decayTimersRef = useRef<Map<string, number>>(new Map());

  // Sync theme
  useEffect(() => {
    if (theme) {
      setResolvedTheme(theme);
      return;
    }
    setResolvedTheme(detectTheme());
    if (typeof document === 'undefined' || typeof MutationObserver === 'undefined') return;
    const obs = new MutationObserver(() => setResolvedTheme(detectTheme()));
    obs.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
    return () => obs.disconnect();
  }, [theme]);

  // Build fast token -> entry lookup
  const tokenIndex = useMemo(() => {
    const map = new Map<string, HotkeyHudEntry[]>();
    for (const col of columns) {
      for (const item of col.items) {
        for (const tok of item.matchTokens) {
          const norm = tok.toLowerCase();
          const arr = map.get(norm) ?? [];
          arr.push(item);
          map.set(norm, arr);
        }
      }
    }
    return map;
  }, [columns]);

  // Live physical key-press highlight + subtle playGlassTick
  useEffect(() => {
    if (!open || !liveKeyHighlight || typeof window === 'undefined') return;
    const timers = decayTimersRef.current;

    const triggerHighlight = (entry: HotkeyHudEntry) => {
      const existing = timers.get(entry.id);
      if (existing !== undefined) {
        window.clearTimeout(existing);
      }
      setPressedIds((prev) => (prev[entry.id] ? prev : { ...prev, [entry.id]: true }));
      setLastPressedLabel(`${entry.keys.join(' + ')} · ${entry.label}`);

      const tid = window.setTimeout(() => {
        timers.delete(entry.id);
        setPressedIds((prev) => {
          if (!prev[entry.id]) return prev;
          const next = { ...prev };
          delete next[entry.id];
          return next;
        });
      }, 280);
      timers.set(entry.id, tid);
    };

    const onKeyDown = (e: KeyboardEvent) => {
      if (variant === 'modal' && e.key === 'Escape' && onClose) {
        e.preventDefault();
        e.stopPropagation();
        onClose();
        return;
      }

      const tokens = normalizeEventTokens(e);
      let matched = false;
      // Prefer modifier combo match first (e.g. ctrl+k before plain k)
      for (let i = tokens.length - 1; i >= 0; i -= 1) {
        const entries = tokenIndex.get(tokens[i]);
        if (entries && entries.length > 0) {
          for (const entry of entries) {
            triggerHighlight(entry);
          }
          matched = true;
          break;
        }
      }
      if (matched && !e.repeat) {
        playGlassTick(1.08);
      }
    };

    window.addEventListener('keydown', onKeyDown);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      for (const tid of timers.values()) {
        window.clearTimeout(tid);
      }
      timers.clear();
    };
  }, [open, liveKeyHighlight, tokenIndex, variant, onClose]);

  if (!open) return null;

  const isLight = resolvedTheme === 'light';

  const panel = (
    <div
      data-testid="spatial-hotkeys-hud"
      className={`relative rounded-2xl border backdrop-blur-2xl overflow-hidden select-none ${
        variant === 'modal' ? 'w-full max-w-4xl spatial-modal-sheet' : 'w-full'
      } ${className}`}
      style={{
        backgroundColor: isLight
          ? 'rgba(255, 255, 255, 0.92)'
          : 'rgba(13, 17, 30, 0.90)',
        borderColor: isLight
          ? 'rgba(15, 23, 42, 0.12)'
          : 'rgba(255, 255, 255, 0.14)',
        boxShadow: isLight
          ? '0 22px 54px rgba(15, 23, 42, 0.14), inset 0 1px 0 rgba(255, 255, 255, 0.98)'
          : '0 26px 64px rgba(0, 0, 0, 0.60), inset 0 1px 0 rgba(255, 255, 255, 0.14)',
      }}
    >
      {/* Header Telemetry Bar */}
      <div className="px-4 py-3 border-b border-studio-border flex items-center justify-between gap-3">
        <div className="flex items-center gap-2 min-w-0">
          <span className="w-7 h-7 rounded-xl studio-badge-indigo flex items-center justify-center shrink-0">
            <Keyboard className="w-3.5 h-3.5" />
          </span>
          <div className="min-w-0">
            <div className="text-xs font-bold text-studio-text truncate">
              2100 空间工作台快捷键矩阵
            </div>
            <div className="text-[10px] text-studio-muted truncate">
              {lastPressedLabel
                ? `实时感应：${lastPressedLabel}`
                : '按下键盘任意已收录按键，对应玻璃键帽将即时点亮'}
            </div>
          </div>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          {liveKeyHighlight && (
            <span className="hidden sm:inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full studio-badge-emerald text-[10px] font-semibold">
              <span className="w-1.5 h-1.5 rounded-full bg-emerald-400" />
              按键实时感应
            </span>
          )}
          {onClose && (
            <button
              type="button"
              data-testid="spatial-hotkeys-hud-close"
              aria-label="关闭快捷键矩阵"
              onClick={() => {
                playGlassTick(0.86);
                onClose();
              }}
              className="w-7 h-7 rounded-lg flex items-center justify-center text-studio-muted hover:text-studio-text hover:bg-studio-hover transition"
            >
              <X className="w-4 h-4" />
            </button>
          )}
        </div>
      </div>

      {/* 4-Column Architectural Shortcut Matrix */}
      <div className="p-4 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
        {columns.map((col) => {
          const badgeClass =
            col.accent === 'amber'
              ? 'studio-badge-amber'
              : col.accent === 'cyan'
                ? 'studio-badge-cyan'
                : col.accent === 'emerald'
                  ? 'studio-badge-emerald'
                  : 'studio-badge-indigo';

          return (
            <div
              key={col.id}
              data-testid={`hotkeys-col-${col.id}`}
              className="rounded-xl border p-2.5 space-y-2"
              style={{
                backgroundColor: isLight
                  ? 'rgba(246, 248, 253, 0.76)'
                  : 'rgba(20, 26, 43, 0.62)',
                borderColor: isLight
                  ? 'rgba(15, 23, 42, 0.08)'
                  : 'rgba(255, 255, 255, 0.08)',
                boxShadow: isLight
                  ? 'inset 0 1px 0 rgba(255, 255, 255, 0.92)'
                  : 'inset 0 1px 0 rgba(255, 255, 255, 0.08)',
              }}
            >
              <div className="flex items-center gap-1.5 pb-1.5 border-b border-studio-border">
                <span
                  className={`w-5 h-5 rounded-md flex items-center justify-center shrink-0 ${badgeClass}`}
                >
                  {col.icon ?? <Keyboard className="w-3 h-3" />}
                </span>
                <span className="text-[11px] font-bold text-studio-text truncate">
                  {col.title}
                </span>
              </div>

              <div className="space-y-1.5">
                {col.items.map((item) => {
                  const isPressed = Boolean(pressedIds[item.id]);
                  return (
                    <div
                      key={item.id}
                      data-testid={`hotkey-row-${item.id}`}
                      data-pressed={isPressed ? '1' : '0'}
                      className="flex items-center justify-between gap-2 px-1.5 py-1 rounded-lg transition-all duration-150"
                      style={{
                        backgroundColor: isPressed
                          ? isLight
                            ? 'rgba(79, 70, 229, 0.14)'
                            : 'rgba(99, 102, 241, 0.28)'
                          : 'transparent',
                        boxShadow: isPressed
                          ? 'inset 0 0 0 1px rgba(129, 140, 248, 0.55)'
                          : 'none',
                      }}
                    >
                      <span
                        className={`text-[11px] truncate transition-colors ${
                          isPressed
                            ? 'font-semibold text-studio-text'
                            : 'text-studio-secondary'
                        }`}
                      >
                        {item.label}
                      </span>

                      <div className="flex items-center gap-1 shrink-0">
                        {item.keys.map((k, kIdx) => (
                          <kbd
                            key={`${item.id}-${kIdx}`}
                            className="inline-flex items-center justify-center min-w-[22px] h-[20px] px-1.5 rounded-md font-mono text-[10px] font-semibold transition-all duration-100"
                            style={{
                              transform: isPressed ? 'scale(0.92) translateY(1px)' : 'scale(1)',
                              backgroundColor: isPressed
                                ? '#4f46e5'
                                : isLight
                                  ? '#ffffff'
                                  : 'rgba(255, 255, 255, 0.08)',
                              color: isPressed
                                ? '#ffffff'
                                : isLight
                                  ? '#1e293b'
                                  : '#e2e8f0',
                              border: `1px solid ${
                                isPressed
                                  ? 'rgba(199, 210, 254, 0.9)'
                                  : isLight
                                    ? 'rgba(15, 23, 42, 0.16)'
                                    : 'rgba(255, 255, 255, 0.18)'
                              }`,
                              boxShadow: isPressed
                                ? '0 0 14px rgba(99, 102, 241, 0.78)'
                                : isLight
                                  ? '0 1px 0 rgba(15, 23, 42, 0.14)'
                                  : '0 1px 0 rgba(0, 0, 0, 0.45)',
                            }}
                          >
                            {k}
                          </kbd>
                        ))}
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          );
        })}
      </div>

      {footerSlot && (
        <div className="px-4 py-2.5 border-t border-studio-border flex items-center justify-between gap-2">
          {footerSlot}
        </div>
      )}
    </div>
  );

  if (variant === 'modal') {
    return (
      <div
        data-testid="spatial-hotkeys-hud-backdrop"
        className="fixed inset-0 z-[72] spatial-modal-backdrop flex items-center justify-center p-4"
        onClick={() => onClose?.()}
      >
        <div onClick={(e) => e.stopPropagation()} className="w-full max-w-4xl">
          {panel}
        </div>
      </div>
    );
  }

  return panel;
};
