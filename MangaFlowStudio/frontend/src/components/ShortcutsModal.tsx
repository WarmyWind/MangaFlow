import React from 'react';
import { Compass, Keyboard, Sparkles, X } from 'lucide-react';
import { SpatialHotkeysHud } from './spatial2100';
import type { StudioMode } from '../types/studio';

interface ShortcutsModalProps {
  open: boolean;
  studioMode: StudioMode;
  onToggleStudioMode: () => void;
  onStartSpotlightTour?: () => void;
  onClose: () => void;
}

interface ShortcutRow {
  keys: string[];
  label: string;
  desc: string;
}

const SHORTCUT_GROUPS: { title: string; items: ShortcutRow[] }[] = [
  {
    title: '画布导航与缩放',
    items: [
      { keys: ['Space', '拖拽'], label: '平移画布', desc: '按住空格键拖动查看任意局部细节' },
      { keys: ['1'], label: '适应窗口', desc: '整页完美居中铺满视口' },
      { keys: ['2'], label: '100% 原寸', desc: '像素级核对线条、文字与网点' },
      { keys: ['3'], label: '150% 精修', desc: '放大检视面部表情与气泡边距' },
      { keys: ['S'], label: '选择工具', desc: '点选分格与拖拽气泡位置' },
      { keys: ['H'], label: '抓手工具', desc: '切换持续平移模式' },
    ],
  },
  {
    title: '局部修图画笔 (Inpaint)',
    items: [
      { keys: ['B'], label: '画笔涂抹', desc: '打开局部重绘或切换涂抹画笔' },
      { keys: ['E'], label: '橡皮擦', desc: '擦除多余遮罩区域' },
      { keys: ['['], label: '缩小画笔', desc: '精细修补眼睛、手指等微区' },
      { keys: [']'], label: '放大画笔', desc: '快速涂抹背景或服装大区' },
      { keys: ['I'], label: '局部重绘', desc: '打开当前分格涂抹修图工作室' },
    ],
  },
  {
    title: '视图与沉浸浏览',
    items: [
      { keys: ['Ctrl', 'K'], label: '2100 全局命令面板', desc: '毫秒级搜索执行全站动作、跳转任意页码与切换工程' },
      { keys: ['V'], label: '沉浸阅读模式', desc: '全屏预览：实体双页对开 / 单页 / 手机条漫 / 动态漫画' },
      { keys: ['G'], label: '全书分镜墙', desc: '鸟瞰全书 3D 卡片缩略图与四维体检分，一键整页修复' },
      { keys: ['R'], label: '人设对照板', desc: '呼出画布侧边浮动角色三视图与配色锁' },
      { keys: ['?'], label: '快捷键指南', desc: '随时打开或关闭本快捷帮助面板' },
    ],
  },
  {
    title: '编辑与弹窗控制',
    items: [
      { keys: ['Ctrl', 'Z'], label: '撤销', desc: '撤销人类编辑或 AI 协同修改（含画图回滚）' },
      { keys: ['Ctrl', 'Shift', 'Z'], label: '重做', desc: '恢复刚撤销的操作（也支持 Ctrl+Y）' },
      { keys: ['双击气泡'], label: '原位改字', desc: '直接在画布上修改气泡台词，Esc 自动提交' },
      { keys: ['Delete'], label: '删除气泡', desc: '移除当前选中的对白、拟声或贴纸' },
      { keys: ['Esc'], label: '关闭浮层', desc: '逐层关闭当前最顶层弹窗或罗盘浮层' },
    ],
  },
];

export const ShortcutsModal: React.FC<ShortcutsModalProps> = ({
  open,
  studioMode,
  onToggleStudioMode,
  onStartSpotlightTour,
  onClose,
}) => {
  if (!open) return null;

  return (
    <div
      data-testid="shortcuts-modal"
      className="fixed inset-0 z-50 spatial-modal-backdrop flex items-center justify-center p-4"
      onClick={onClose}
    >
      <div
        className="w-full max-w-3xl max-h-[86vh] rounded-2xl spatial-modal-sheet bg-studio-panel border border-studio-borderStrong flex flex-col overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="h-14 px-5 border-b border-studio-border flex items-center justify-between shrink-0">
          <div className="flex items-center gap-2.5">
            <div className="w-8 h-8 rounded-lg studio-badge-indigo flex items-center justify-center">
              <Keyboard className="w-4 h-4" />
            </div>
            <div>
              <h2 className="text-sm font-semibold text-studio-text">快捷键与新手 / 专业模式指南</h2>
              <p className="text-[11px] text-studio-muted">
                新手轻松画漫画 · 专业画师键盘流极速精修
              </p>
            </div>
          </div>
          <button
            type="button"
            data-testid="shortcuts-modal-close-btn"
            onClick={onClose}
            className="w-8 h-8 rounded-lg hover:bg-studio-surface flex items-center justify-center text-studio-muted hover:text-studio-text transition"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="flex-1 min-h-0 overflow-y-auto studio-scroll p-5 space-y-4">
          {/* Mode Tip Card */}
          <div className="rounded-xl bg-studio-surface border border-studio-border p-3.5 flex items-center justify-between gap-3 flex-wrap">
            <div className="space-y-0.5 min-w-0">
              <div className="text-xs font-semibold text-studio-text flex items-center gap-1.5">
                <Sparkles className="w-3.5 h-3.5 studio-accent-text" />
                <span>
                  当前处于：{studioMode === 'easy' ? '新手引导模式 (Easy Mode)' : '专业工作台模式 (Pro Studio)'}
                </span>
              </div>
              <p className="text-[11px] text-studio-muted">
                {studioMode === 'easy'
                  ? '已为您自动折叠 CFG / 采样器 / LoRA 底层参数，专注 5 步画漫画、一键画风与四维 AI 自动质检。'
                  : '已展开全链路精准控制：单格模型/LoRA/BiRefNet、7 步管线与 MCP/CLI 命令总线。'}
              </p>
            </div>
            <div className="flex items-center gap-2 shrink-0">
              {onStartSpotlightTour && (
                <button
                  type="button"
                  data-testid="shortcuts-relaunch-tour-btn"
                  onClick={() => {
                    onClose();
                    onStartSpotlightTour();
                  }}
                  className="h-8 px-3 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-semibold flex items-center gap-1.5 shadow-sm"
                >
                  <Compass className="w-3.5 h-3.5" />
                  <span>4 步交互功能导览</span>
                </button>
              )}
              <button
                type="button"
                onClick={onToggleStudioMode}
                className="h-8 px-3 rounded-lg studio-soft-indigo-btn text-xs font-semibold shrink-0"
              >
                切换至{studioMode === 'easy' ? '专业模式' : '新手模式'}
              </button>
            </div>
          </div>

          {/* Project 2100 Live Physical Key-Highlight Hotkeys HUD */}
          <SpatialHotkeysHud open={open} variant="panel" liveKeyHighlight />

          <div className="grid grid-cols-1 md:grid-cols-2 gap-3.5">
            {SHORTCUT_GROUPS.map((grp) => (
              <div
                key={grp.title}
                className="rounded-xl bg-studio-surface/70 border border-studio-border p-3.5 space-y-2.5"
              >
                <div className="text-xs font-semibold text-studio-text border-b border-studio-border pb-1.5">
                  {grp.title}
                </div>
                <div className="space-y-2">
                  {grp.items.map((item) => (
                    <div key={item.label} className="flex items-start justify-between gap-2 text-xs">
                      <div className="min-w-0">
                        <div className="font-medium text-studio-text">{item.label}</div>
                        <div className="text-[10.5px] text-studio-muted leading-snug">{item.desc}</div>
                      </div>
                      <div className="flex items-center gap-1 shrink-0 pt-0.5">
                        {item.keys.map((k, idx) => (
                          <React.Fragment key={k}>
                            <kbd className="px-1.5 py-0.5 rounded bg-studio-panel border border-studio-borderStrong text-[10.5px] font-mono font-semibold text-studio-text shadow-sm">
                              {k}
                            </kbd>
                            {idx < item.keys.length - 1 && (
                              <span className="text-[10px] text-studio-muted">+</span>
                            )}
                          </React.Fragment>
                        ))}
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
};
