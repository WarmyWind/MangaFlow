import React, { useEffect, useState } from 'react';
import {
  Check,
  ClipboardCopy,
  Code2,
  Radio,
  Search,
  ShieldCheck,
  Sparkles,
  Terminal,
  X,
} from 'lucide-react';
import { studioApi } from '../api/client';
import { FALLBACK_WORKFLOW_GUIDE, requirementBadgeMeta } from '../utils/workflowGates';
import type { DaemonInfo, DesktopInfo, WorkflowGuideResponse } from '../types/studio';

interface AiBridgeModalProps {
  open: boolean;
  daemon: DaemonInfo | null;
  desktopInfo: DesktopInfo | null;
  wsConnected: boolean;
  lastAiEventLabel: string;
  onClose: () => void;
}

interface McpToolItem {
  name: string;
  description: string;
  inputSchema: Record<string, unknown>;
}

const TOOL_META_ZH: Record<string, { cat: string; badge: string; zh: string }> = {
  project_list: { cat: '工程', badge: 'studio-badge-indigo', zh: '列出工作区全部漫画工程及进度' },
  project_open: { cat: '工程', badge: 'studio-badge-indigo', zh: '打开指定工程并在桌面画布切换页面' },
  project_create: { cat: '工程', badge: 'studio-badge-indigo', zh: '创建独立漫画项目并持久化剧本/人设/画风/引擎设定' },
  project_get_config: { cat: '工程', badge: 'studio-badge-indigo', zh: '读取项目完整持久化设定（剧本游标/人设/画风/MOSS参数）' },
  project_update_config: { cat: '工程', badge: 'studio-badge-indigo', zh: '修改并持久化项目剧本、角色圣经、画风或引擎默认参数' },
  project_continue_pages: { cat: '生成', badge: 'studio-badge-emerald', zh: '沿用项目设定增量续写/绘制后续几页（支持临时覆盖）' },
  page_regenerate: { cat: '生成', badge: 'studio-badge-amber', zh: '沿用或修改配置单独重新生成指定页码并保留历史回滚' },
  novel_to_manga: { cat: '生成', badge: 'studio-badge-amber', zh: '从参考小说一键生成多页漫画' },
  comic_to_manga: { cat: '生成', badge: 'studio-badge-amber', zh: '对参考漫画执行上色/精修/风格重绘' },
  job_status: { cat: '生成', badge: 'studio-badge-amber', zh: '查询实时逐页与分格绘制进度' },
  job_cancel: { cat: '生成', badge: 'studio-badge-amber', zh: '中止正在运行的生成任务' },
  panel_get_params: { cat: '分格', badge: 'studio-badge-cyan', zh: '读取单格完整生图参数、LoRA与历史' },
  panel_update_params: { cat: '分格', badge: 'studio-badge-cyan', zh: '修改单格参数并实时同步桌面检查器' },
  panel_regenerate: { cat: '分格', badge: 'studio-badge-cyan', zh: '单格文生图重绘或图生图微调' },
  panel_inpaint: { cat: '分格', badge: 'studio-badge-rose', zh: '按遮罩或边界框执行局部重绘与羽化融合' },
  panel_rollback: { cat: '分格', badge: 'studio-badge-cyan', zh: '将单格画面与参数回滚到指定历史版本' },
  panel_bg_dedetail: { cat: '分格', badge: 'studio-badge-cyan', zh: 'BiRefNet 角色前景保护仅背景降细节（像素级无损留档可回滚）' },
  canvas_get_state: { cat: '画布', badge: 'studio-badge-emerald', zh: '读取当前页权威场景图（分格+气泡坐标）' },
  bubble_add: { cat: '嵌字', badge: 'studio-badge-emerald', zh: '实时向画布添加对白/呐喊/内心/拟声气泡' },
  bubble_update: { cat: '嵌字', badge: 'studio-badge-emerald', zh: '修改气泡文字、字号、竖排/横排与样式' },
  bubble_move: { cat: '嵌字', badge: 'studio-badge-emerald', zh: '移动或缩放画布中的气泡位置与尺寸' },
  bubble_delete: { cat: '嵌字', badge: 'studio-badge-rose', zh: '按 ID 删除画布上的指定气泡' },
  page_reletter: { cat: '嵌字', badge: 'studio-badge-emerald', zh: '运行离线智能避脸重排嵌字并刷新画布' },
  project_set_lettering_font: { cat: '嵌字', badge: 'studio-badge-emerald', zh: '一键切换单页或全项目对白/旁白/拟声字体并重绘合页' },
  page_compose: { cat: '导出', badge: 'studio-badge-indigo', zh: '重新合页并导出高清整页与工程包' },
  page_export_pdf: { cat: '导出', badge: 'studio-badge-indigo', zh: '合页并返回出版级 PDF 本地路径与链接' },
  page_snapshot: { cat: '观测', badge: 'studio-badge-neutral', zh: '截取整页视觉快照与精确分格/气泡坐标' },
  panel_snapshot: { cat: '观测', badge: 'studio-badge-neutral', zh: '获取单格高清图像快照与完整参数' },
  catalog_models: { cat: '观测', badge: 'studio-badge-neutral', zh: '实时探测 ComfyUI 模型/LoRA/显存与风格目录' },
  pipeline_status: { cat: '分步', badge: 'studio-badge-indigo', zh: '读取 7 步分步工作流完整进度、快照与质检状态' },
  step_bible_extract: { cat: '分步', badge: 'studio-badge-indigo', zh: '步骤 2A：从剧本自动提取角色与场景设定集（不生图）' },
  step_ref_generate: { cat: '分步', badge: 'studio-badge-amber', zh: '步骤 2B：绘制角色与场景设定参考图' },
  step_storyboard_plan: { cat: '分步', badge: 'studio-badge-indigo', zh: '步骤 3A：纯规划多页分镜脚本与版面（不生图）' },
  step_storyboard_update: { cat: '分步', badge: 'studio-badge-indigo', zh: '步骤 3B：切换单页版面模板或编辑分格剧情与对白' },
  step_prompts_compile: { cat: '分步', badge: 'studio-badge-cyan', zh: '步骤 4：编译双语自然语言/Danbooru/MOSS 提示词' },
  step_postprocess: { cat: '分步', badge: 'studio-badge-emerald', zh: '步骤 6：执行离线嵌字重排、黑白网点化、墨线归一化或仅背景降细节' },
  step_qa_validate: { cat: '分步', badge: 'studio-badge-emerald', zh: '步骤 7A：执行全工程完整性体检并输出评分与修复定位' },
  lora_recommend: { cat: 'LoRA', badge: 'studio-badge-pink', zh: '按画风与架构智能推荐精选 LoRA 并检测本地安装状态' },
  lora_download: { cat: 'LoRA', badge: 'studio-badge-pink', zh: '原子下载精选/HuggingFace/Civitai LoRA 至 ComfyUI 目录' },
  character_template_list: { cat: '模板', badge: 'studio-badge-indigo', zh: '列出全局人设模板库（含多参考图、一致性文本与生图参数）' },
  character_template_save: { cat: '模板', badge: 'studio-badge-indigo', zh: '将项目角色归档为人设模板，或直接新建/更新人设模板' },
  character_template_apply: { cat: '模板', badge: 'studio-badge-emerald', zh: '将已保存的人设模板一键复用到目标漫画项目（含参考图与参数）' },
  panel_visual_qa: { cat: '质检', badge: 'studio-badge-emerald', zh: '对单格运行面部/全身关节/服饰道具/场景光影四维视觉质检' },
  page_visual_qa: { cat: '质检', badge: 'studio-badge-emerald', zh: '对整页所有分格运行四维视觉质检并汇总健康分' },
  panel_auto_repair: { cat: '质检', badge: 'studio-badge-amber', zh: '针对四维质检缺陷执行 AI 定向修复并在退化时自动回滚' },
  characters_drift_lint: { cat: '人设', badge: 'studio-badge-amber', zh: '扫描角色设定中的高漂移微米细节并支持一键优化清理' },
  pro_preset_list: { cat: '预设', badge: 'studio-badge-indigo', zh: '获取精选商业漫画画风预设列表（自动匹配字体/构图/节奏）' },
  project_apply_pro_preset: { cat: '预设', badge: 'studio-badge-indigo', zh: '一键将商业画风预设应用到项目（画风/字体/引擎默认参数）' },
  page_export_webtoon: { cat: '导出', badge: 'studio-badge-indigo', zh: '将漫画多页无缝拼接导出为手机条漫长图 PNG' },
  page_export_cbz: { cat: '导出', badge: 'studio-badge-indigo', zh: '打包导出国际通用漫画阅读器格式 (.cbz)' },
  project_visual_qa: { cat: '质检', badge: 'studio-badge-emerald', zh: '对全书所有已生成页面执行四维视觉质检并汇总缺陷清单' },
  page_smart_bubbles: { cat: '嵌字', badge: 'studio-badge-emerald', zh: 'AI 自动避开人物面部与画格边界，智能重排本页气泡位置' },
  page_auto_repair: { cat: '质检', badge: 'studio-badge-amber', zh: '对指定页全部待修分格依次执行 AI 定向修复与防退化回滚' },
  studio_doctor: { cat: '体检', badge: 'studio-badge-emerald', zh: '工作台一键环境自检（ComfyUI/模型/字体/模板/API/桌面壳）' },
  sfx_preset_list: { cat: '特效', badge: 'studio-badge-rose', zh: '获取 6 套艺术拟声词预设、4 类画格漫感特效与 6 种情绪贴纸目录' },
  panel_set_fx: { cat: '特效', badge: 'studio-badge-rose', zh: '为指定分格叠加/更新集中线、速度线、网点暗角或闪光高光特效' },
  page_add_sticker: { cat: '特效', badge: 'studio-badge-pink', zh: '在页面/分格上盖章添加怒筋、汗滴、闪光星、电弧等矢量情绪贴纸' },
  page_delete_sticker: { cat: '特效', badge: 'studio-badge-rose', zh: '按 ID 删除画布上的指定矢量情绪贴纸' },
  page_apply_layout_template: { cat: '版面', badge: 'studio-badge-indigo', zh: '画布一键切换多格分镜版式（完整保留已有画面、角色绑定与气泡）' },
  page_swap_panels: { cat: '版面', badge: 'studio-badge-indigo', zh: '互换同页两个分格的画面、参数历史与气泡位置' },
  page_update_style: { cat: '版面', badge: 'studio-badge-indigo', zh: '实时切换页氛围底色（日常白/回忆黑/暗金）、框线粗细、格距与满出血破框' },
  director_chips_catalog: { cat: '导演', badge: 'studio-badge-cyan', zh: '获取 4 轴 20 个镜头与情绪导演可视化标签目录（景别/机位/光影/情绪）' },
  panel_apply_director_chips: { cat: '导演', badge: 'studio-badge-cyan', zh: '一键将所选镜头与情绪导演标签编译写入分格双语提示词并同步镜头角色' },
  panel_compare_versions: { cat: '分格', badge: 'studio-badge-cyan', zh: '获取同分格任意两个历史版本图像及 seed/模型/步数/提示词参数差异' },
  project_animatic_timeline: { cat: '动态漫画', badge: 'studio-badge-pink', zh: '读取全书分格与气泡，生成动态漫画 Ken Burns 镜头关键帧时间线' },
  page_export_animatic_html: { cat: '导出', badge: 'studio-badge-pink', zh: '导出 100% 离线自包含 HTML5 动态漫画播放器（支持 16:9 与 9:16 竖屏）' },
  project_localization_status: { cat: '出海', badge: 'studio-badge-cyan', zh: '查询工程当前激活语言、已翻译音轨覆盖率与全书台词对照表' },
  project_localize_pages: { cat: '出海', badge: 'studio-badge-cyan', zh: '一键将单页或全书翻译为 EN/JA/KO 并自动切换横竖排与避脸重排' },
  project_set_language: { cat: '出海', badge: 'studio-badge-cyan', zh: '无损切换全书画布与导出的激活语言音轨（zh/en/ja/ko）' },
  project_update_translation: { cat: '出海', badge: 'studio-badge-cyan', zh: '逐句精修单条气泡的多语译文并实时同步画布与合页' },
  vram_status: { cat: '显存', badge: 'studio-badge-emerald', zh: '实时读取本机 GPU 显存占用与 ComfyUI 空闲自动释放策略' },
  vram_release: { cat: '显存', badge: 'studio-badge-emerald', zh: '一键向 ComfyUI 发送模型卸载与清缓存指令，立即释放 GPU 显存' },
  vram_set_policy: { cat: '显存', badge: 'studio-badge-emerald', zh: '配置生图任务结束后空闲自动释放显存开关与等待秒数' },
  gflow_status: { cat: '云端', badge: 'studio-badge-indigo', zh: '0 点数检测 gflow 登录、剩余 AI Credits、在役视频模型与静态 FFmpeg' },
  animatic_voice_cast: { cat: '配音', badge: 'studio-badge-pink', zh: '读取项目各说话角色及当前 AI 神经网络配音声线映射表' },
  animatic_set_voice_cast: { cat: '配音', badge: 'studio-badge-pink', zh: '更新各角色的 Edge Neural TTS 声线、语速与音调配置' },
  project_export_animatic_mp4: { cat: '动态漫画', badge: 'studio-badge-rose', zh: '零本地显存生成真实 MP4 动态漫画视频 + 分角色 AI 配音 + .SRT 字幕' },
  animatic_beat_gflow_video: { cat: '云端', badge: 'studio-badge-amber', zh: '严格单任务锁 + 二次扣点确认：调用 gflow 将单个高光分格升级为云端 AI 动态镜头' },
  animatic_list_clips: { cat: '动态漫画', badge: 'studio-badge-pink', zh: '列出当前项目已缓存的云端 AI 动态镜头片段与预览地址' },
  animatic_list_living_panels: { cat: '动态格', badge: 'studio-badge-pink', zh: '读取动态漫画每格的 2.5D 演出类型、效果预设、归一化坐标框与智能主格推荐' },
  animatic_set_living_panel: { cat: '动态格', badge: 'studio-badge-pink', zh: '将指定分格设为静态原画、2.5D 景深/破格/流光/一击演出或云端 AI 活画格' },
  animatic_auto_populate_living_panels: { cat: '动态格', badge: 'studio-badge-pink', zh: '按黄金稀疏法则（15–22%）为全本漫画自动精选高光 2.5D 动态格' },
  animatic_panel_layers: { cat: '2.5D分层', badge: 'studio-badge-indigo', zh: '0 显存分离指定分格的干净背景 (bg)、透明前景人物 (fg) 与局部发光掩码 (glow)' },
  sfx_list_presets: { cat: '音效', badge: 'studio-badge-amber', zh: '获取 8 种内置程序化漫画拟声音效目录（爆炸/打击/电流/疾风/机械/雨声/风声/重音）' },
  list_redraw_modes: { cat: '重绘', badge: 'studio-badge-amber', zh: '获取 4 大商业漫画重绘模式目录与推荐忠实度/去噪参数' },
  comic_source_inspect: { cat: '重绘', badge: 'studio-badge-amber', zh: '扫描多话 PDF/MOBI/CBZ 漫画源文件总页数、推荐章节区间与缩略图地址' },
  project_source_page_info: { cat: '重绘', badge: 'studio-badge-amber', zh: '查询漫画重绘工程每页对应的原漫对照图状态与访问地址' },
  style_lock_get: { cat: '画风锁', badge: 'studio-badge-indigo', zh: '读取工程 Style Lock v2 主画风视觉锚点、指纹特征、护盾开关与候选锚点列表' },
  style_lock_update: { cat: '画风锁', badge: 'studio-badge-indigo', zh: '更新主画风锚点、场景连贯锚点、性别/画风护盾与 BiRefNet 防透明核心锁配置' },
  style_coherence_audit: { cat: '画风锁', badge: 'studio-badge-emerald', zh: '零本地显存执行全本画风一致性体检，定位异常漂移分格与人设参考图画风差异' },
  style_harmonize_pages: { cat: '画风锁', badge: 'studio-badge-cyan', zh: '对指定页执行可逆式 CIELAB 同场景色调微调，保护 L*<28 黑色手绘线条不被淡化' },
  workflow_guide: { cat: '协议', badge: 'studio-badge-indigo', zh: '获取 6 大标准人工确认闸口规范与可直接复制给 Agent 的交互提示词模板' },
  workflow_gate_status: { cat: '协议', badge: 'studio-badge-indigo', zh: '查询工程当前确认闸口开关、已确认节点与待审核等待节点' },
  workflow_gate_confirm: { cat: '协议', badge: 'studio-badge-emerald', zh: '标记指定创作闸口已确认或切换全自动模式并推进下一阶段' },
  style_template_list: { cat: '画风模板', badge: 'studio-badge-indigo', zh: '列出全部 12 套内置主流商业漫风模板与用户自定义画风模板（含本机就绪状态）' },
  style_template_get: { cat: '画风模板', badge: 'studio-badge-indigo', zh: '读取指定画风模板完整三轨提示词、LoRA 配方与可下载扩展清单' },
  style_template_create: { cat: '画风模板', badge: 'studio-badge-emerald', zh: '新建并持久化个人自定义画风模板（含模型/LoRA/三轨提示词/字体）' },
  style_template_update: { cat: '画风模板', badge: 'studio-badge-emerald', zh: '更新自定义画风模板配置（内置模板受只读保护，可先克隆）' },
  style_template_delete: { cat: '画风模板', badge: 'studio-badge-rose', zh: '删除用户自定义画风模板' },
  style_template_clone: { cat: '画风模板', badge: 'studio-badge-indigo', zh: '将任意内置或自定义画风模板一键克隆为可编辑副本' },
  style_template_save_from_project: { cat: '画风模板', badge: 'studio-badge-emerald', zh: '从当前漫画工程提取画风、底模、LoRA 与字体保存为可复用画风模板' },
  style_template_apply: { cat: '画风模板', badge: 'studio-badge-amber', zh: '一键将画风模板套用到目标项目并按需重编译全部三轨分格提示词' },
};

export const AiBridgeModal: React.FC<AiBridgeModalProps> = ({
  open,
  daemon,
  desktopInfo,
  wsConnected,
  lastAiEventLabel,
  onClose,
}) => {
  const [tools, setTools] = useState<McpToolItem[]>([]);
  const [openaiSchema, setOpenaiSchema] = useState<string>('');
  const [geminiSchema, setGeminiSchema] = useState<string>('');
  const [search, setSearch] = useState('');
  const [copied, setCopied] = useState<string>('');
  const [workflowGuide, setWorkflowGuide] = useState<WorkflowGuideResponse>(FALLBACK_WORKFLOW_GUIDE);
  const [guideModeTab, setGuideModeTab] = useState<'novel2manga' | 'manga2manga'>('novel2manga');

  useEffect(() => {
    if (!open) return;
    void studioApi.getToolsSchema('all').then((res) => {
      setTools(res.mcp || []);
      setOpenaiSchema(JSON.stringify(res.openai || [], null, 2));
      setGeminiSchema(JSON.stringify(res.gemini || [], null, 2));
    });
    void studioApi
      .getWorkflowGuide({ mode: 'all', pages: 4 })
      .then((guide) => {
        if (guide && guide.agent_prompt_template_md) {
          setWorkflowGuide(guide);
        }
      })
      .catch(() => {
        // fallback guide remains active if endpoint is not mounted yet
      });
  }, [open]);

  if (!open) return null;

  const mcpConfigJson =
    desktopInfo?.mcp_config_json ||
    JSON.stringify(
      {
        mcpServers: {
          'mangaflow-studio': {
            command: 'uv',
            args: [
              'run',
              '--project',
              'D:\\Projects\\MangaWorkflow\\MangaFlowStudio',
              'python',
              '-m',
              'mangaflow_studio_core.mcp_server',
            ],
            cwd: 'D:\\Projects\\MangaWorkflow\\MangaFlowStudio',
            env: { PYTHONPATH: 'D:\\Projects\\MangaWorkflow\\MangaFlowStudio' },
          },
        },
      },
      null,
      2,
    );

  const cliSnippet = [
    '# 查看本地桌面守护进程状态',
    'python -m mangaflow_studio_core.ctl daemon-status',
    '# 列出全部统一命令（table / openai / gemini / mcp）',
    'python -m mangaflow_studio_core.ctl list-tools --format table',
    '# 实时在画布添加气泡并同步到桌面',
    'python -m mangaflow_studio_core.ctl bubble_add --project-id demo --page 1 --text "冲啊！" --kind shout',
  ].join('\n');

  const copy = async (key: string, txt: string) => {
    try {
      await navigator.clipboard.writeText(txt);
      setCopied(key);
      window.setTimeout(() => setCopied(''), 1800);
    } catch {
      // ignore
    }
  };

  const filteredTools = tools.filter((t) => {
    if (!search.trim()) return true;
    const q = search.trim().toLowerCase();
    const meta = TOOL_META_ZH[t.name];
    return (
      t.name.toLowerCase().includes(q) ||
      t.description.toLowerCase().includes(q) ||
      (meta?.zh || '').includes(q) ||
      (meta?.cat || '').includes(q)
    );
  });

  return (
    <div
      data-testid="ai-bridge-modal"
      className="fixed inset-0 z-50 spatial-modal-backdrop flex items-center justify-center p-4"
    >
      <div className="w-full max-w-5xl max-h-[88vh] rounded-2xl spatial-modal-sheet bg-studio-panel border border-studio-borderStrong flex flex-col overflow-hidden">
        {/* Header */}
        <div className="h-14 px-5 border-b border-studio-border flex items-center justify-between shrink-0">
          <div className="flex items-center gap-2.5">
            <Radio className={`w-4 h-4 ${wsConnected ? 'text-emerald-500 animate-pulse' : 'text-slate-400'}`} />
            <div>
              <h2 className="text-sm font-semibold text-studio-text">AI / MCP / CLI 实时协同控制中心</h2>
              <p className="text-[11px] text-studio-muted">
                Unified Command Bus ({tools.length || daemon?.tools_count || 93} Tools) · 所有 AI 改图/改字均支持 Ctrl+Z 撤销
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="w-8 h-8 rounded-lg hover:bg-studio-surface flex items-center justify-center text-studio-muted hover:text-studio-text"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Body */}
        <div className="flex-1 min-h-0 overflow-y-auto studio-scroll p-5 space-y-4">
          {/* Status Summary */}
          <div className="grid grid-cols-1 md:grid-cols-3 gap-2.5">
            <div className="rounded-xl bg-studio-surface border border-studio-border p-3">
              <div className="text-[10.5px] text-studio-muted">WebSocket 实时同步</div>
              <div className="mt-1 flex items-center gap-2 text-xs font-semibold">
                <span className={`w-2 h-2 rounded-full ${wsConnected ? 'bg-emerald-500' : 'bg-rose-500'}`} />
                <span className="text-studio-text">{wsConnected ? '已连接 Live Sync' : '重连中…'}</span>
              </div>
              {lastAiEventLabel && (
                <div className="mt-1 text-[10.5px] font-mono studio-accent-text truncate">{lastAiEventLabel}</div>
              )}
            </div>
            <div className="rounded-xl bg-studio-surface border border-studio-border p-3">
              <div className="text-[10.5px] text-studio-muted">Core Daemon 实例</div>
              <div className="mt-1 text-xs font-mono font-semibold text-studio-text">
                PID {daemon?.pid ?? '-'} · {daemon?.mode ?? 'server'}
              </div>
              <div className="mt-1 text-[10.5px] font-mono text-studio-muted truncate">
                {desktopInfo?.daemon_url || window.location.origin}
              </div>
            </div>
            <div className="rounded-xl bg-studio-surface border border-studio-border p-3">
              <div className="text-[10.5px] text-studio-muted">Function Calling Schema 导出</div>
              <div className="mt-2 flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => void copy('openai', openaiSchema)}
                  className="flex-1 h-7 rounded-md bg-studio-panel hover:bg-studio-hover border border-studio-border text-[11px] font-medium text-studio-text flex items-center justify-center gap-1"
                >
                  {copied === 'openai' ? (
                    <Check className="w-3 h-3 text-emerald-500" />
                  ) : (
                    <Code2 className="w-3 h-3 studio-accent-text" />
                  )}
                  <span>OpenAI JSON</span>
                </button>
                <button
                  type="button"
                  onClick={() => void copy('gemini', geminiSchema)}
                  className="flex-1 h-7 rounded-md bg-studio-panel hover:bg-studio-hover border border-studio-border text-[11px] font-medium text-studio-text flex items-center justify-center gap-1"
                >
                  {copied === 'gemini' ? (
                    <Check className="w-3 h-3 text-emerald-500" />
                  ) : (
                    <Code2 className="w-3 h-3 studio-accent-text" />
                  )}
                  <span>Gemini JSON</span>
                </button>
              </div>
            </div>
          </div>

          {/* R7: Copyable Agent HIL Interactive Confirmation Template */}
          <div
            data-testid="agent-workflow-template-card"
            className="rounded-xl bg-studio-surface border border-studio-borderStrong p-4 space-y-3"
          >
            <div className="flex items-start justify-between gap-3 flex-wrap">
              <div className="space-y-0.5">
                <div className="flex items-center gap-2 flex-wrap">
                  <Sparkles className="w-4 h-4 text-indigo-500 shrink-0" />
                  <h3 className="text-xs font-bold text-studio-text">
                    Agent 交互确认模板（HIL 创作闸口协议 v{workflowGuide.version || '2.1'}）
                  </h3>
                  <span className="px-2 py-0.5 rounded-full studio-badge-indigo text-[10px] font-semibold">
                    默认先确认 · 说「无需确认」直出
                  </span>
                </div>
                <p className="text-[11px] text-studio-secondary">
                  本仓库已默认开启零复制自动生效；下方复制按钮仅作为无 MCP 环境的纯网页聊天兜底。
                </p>
              </div>
              <button
                type="button"
                data-testid="copy-agent-template-btn"
                onClick={() => void copy('agent_template', workflowGuide.agent_prompt_template_md)}
                className="h-8 px-3.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-semibold flex items-center gap-1.5 shadow-sm shrink-0"
              >
                {copied === 'agent_template' ? (
                  <Check className="w-3.5 h-3.5" />
                ) : (
                  <ClipboardCopy className="w-3.5 h-3.5" />
                )}
                <span>{copied === 'agent_template' ? '已复制（网页兜底）' : '一键复制给 Agent（网页兜底）'}</span>
              </button>
            </div>

            {/* R8: Zero-Copy Auto-Enforcement Status Banner */}
            <div
              data-testid="agent-zero-copy-banner"
              className="rounded-lg bg-emerald-500/10 border border-emerald-500/40 px-3 py-2.5 space-y-1 text-[11px]"
            >
              <div className="flex items-center gap-1.5 font-bold text-emerald-500">
                <ShieldCheck className="w-4 h-4 shrink-0" />
                <span>已开启零复制自动生效（无需每次手动复制模板）</span>
              </div>
              <div className="text-studio-text leading-relaxed space-y-0.5">
                <div>
                  <strong className="text-emerald-600 dark:text-emerald-400">1. MCP 运行时硬门禁：</strong>
                  Agent 调用批量生图/定妆图（<span className="font-mono">novel_to_manga / comic_to_manga / step_ref_generate / step_panels_render</span>）若未先确认，服务端会自动礼貌拦截并返回含<strong>推荐方案 A/B + 模型/LoRA 权重与预期画面效果</strong>的确认卡（除非显式 <span className="font-mono">auto_approve=true</span>）。
                </div>
                <div>
                  <strong className="text-emerald-600 dark:text-emerald-400">2. 工作区规则与 Skill 自动加载：</strong>
                  仓库已内置 <span className="font-mono">GEMINI.md</span>、<span className="font-mono">CLAUDE.md</span>、<span className="font-mono">.cursor/rules/mangaflow-hil-workflow.mdc</span> 与 <span className="font-mono">.agents/skills/mangaflow-director/SKILL.md</span>，在 Antigravity / Gemini CLI / Claude Code / Cursor / Codex 中自动生效。
                </div>
              </div>
            </div>

            {/* Workflow Mode Gate Matrix */}
            <div className="flex items-center justify-between gap-2 flex-wrap">
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  data-testid="agent-guide-mode-novel"
                  onClick={() => setGuideModeTab('novel2manga')}
                  className={`h-7 px-2.5 rounded-md text-[11px] font-semibold border transition ${
                    guideModeTab === 'novel2manga'
                      ? 'studio-badge-indigo border-indigo-500/40'
                      : 'bg-studio-panel border-studio-border text-studio-secondary hover:text-studio-text'
                  }`}
                >
                  小说漫改闸口
                </button>
                <button
                  type="button"
                  data-testid="agent-guide-mode-redraw"
                  onClick={() => setGuideModeTab('manga2manga')}
                  className={`h-7 px-2.5 rounded-md text-[11px] font-semibold border transition ${
                    guideModeTab === 'manga2manga'
                      ? 'studio-badge-amber border-amber-500/40'
                      : 'bg-studio-panel border-studio-border text-studio-secondary hover:text-studio-text'
                  }`}
                >
                  漫画重绘闸口
                </button>
              </div>
              <div className="flex items-center gap-1.5 flex-wrap text-[10.5px] text-studio-muted">
                <span>MCP Resource:</span>
                <code className="px-1.5 py-0.5 rounded bg-studio-panel border border-studio-border font-mono text-studio-text">
                  mangaflow://workflow/guide
                </code>
              </div>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2">
              {(workflowGuide.workflows?.[guideModeTab]?.gates || []).map((g) => {
                const badge = requirementBadgeMeta(g.requirement);
                return (
                  <div
                    key={g.id}
                    className="rounded-lg bg-studio-panel border border-studio-border p-2.5 flex flex-col justify-between gap-1.5"
                  >
                    <div className="flex items-center justify-between gap-1.5">
                      <span className="text-[10px] font-mono text-studio-muted truncate">{g.id}</span>
                      <span className={`px-1.5 py-0.5 rounded text-[9.5px] font-semibold shrink-0 ${badge.className}`}>
                        {badge.label}
                      </span>
                    </div>
                    <div className="text-[11.5px] font-semibold text-studio-text leading-snug">{g.title}</div>
                  </div>
                );
              })}
            </div>

            <div className="flex items-center gap-1.5 flex-wrap text-[10.5px] text-studio-secondary">
              <span className="font-semibold text-studio-text">免确认跳过口令：</span>
              {(workflowGuide.bypass_phrases || []).slice(0, 6).map((phrase) => (
                <span key={phrase} className="px-1.5 py-0.5 rounded studio-badge-emerald font-mono text-[10px]">
                  {phrase}
                </span>
              ))}
            </div>

            {Array.isArray(workflowGuide.genre_recommendations) && workflowGuide.genre_recommendations.length > 0 && (
              <div data-testid="agent-genre-reco-summary" className="space-y-1.5">
                <div className="text-[11px] font-semibold text-studio-text">
                  内置题材 → 模型 / LoRA / 画风顾问速查（Agent 交互自动带示例推荐）：
                </div>
                <div className="grid grid-cols-1 md:grid-cols-2 gap-1.5">
                  {workflowGuide.genre_recommendations.map((rec) => (
                    <div
                      key={rec.genre_id}
                      className="rounded-lg bg-studio-panel/80 border border-studio-border px-2.5 py-2 space-y-0.5 text-[10.5px]"
                    >
                      <div className="flex items-center justify-between gap-1.5">
                        <span className="font-semibold text-studio-text truncate">{rec.label}</span>
                        <span className="font-mono text-[9.5px] studio-accent-text shrink-0">
                          {String(rec.architecture).toUpperCase()} · {rec.recommended_preset}
                        </span>
                      </div>
                      <p className="text-studio-secondary line-clamp-2 leading-snug">
                        {rec.expected_visual_effect}
                      </p>
                    </div>
                  ))}
                </div>
              </div>
            )}

            <pre
              data-testid="agent-template-preview"
              className="max-h-44 overflow-y-auto studio-scroll p-3 rounded-lg studio-code-block text-[10.5px] font-mono whitespace-pre-wrap break-words leading-relaxed"
            >
              {workflowGuide.agent_prompt_template_md}
            </pre>
          </div>

          {/* Balanced 2-Column MCP + CLI & Live Sync Explanation */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-3 items-stretch">
            <div className="rounded-xl bg-studio-surface border border-studio-border p-3.5 flex flex-col gap-2">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold text-studio-text">
                  MCP Stdio 配置 (Antigravity / Claude / Cursor)
                </span>
                <button
                  type="button"
                  onClick={() => void copy('mcp', mcpConfigJson)}
                  className="h-6 px-2 rounded bg-studio-panel hover:bg-studio-hover border border-studio-border text-[11px] text-studio-secondary flex items-center gap-1"
                >
                  {copied === 'mcp' ? <Check className="w-3 h-3 text-emerald-500" /> : <ClipboardCopy className="w-3 h-3" />}
                  <span>{copied === 'mcp' ? '已复制' : '复制'}</span>
                </button>
              </div>
              <pre className="flex-1 p-3 rounded-lg studio-code-block text-[10.5px] font-mono whitespace-pre-wrap break-words [overflow-wrap:anywhere] leading-relaxed">
                {mcpConfigJson}
              </pre>
            </div>

            <div className="rounded-xl bg-studio-surface border border-studio-border p-3.5 flex flex-col gap-2.5">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold text-studio-text flex items-center gap-1.5">
                  <Terminal className="w-3.5 h-3.5 studio-accent-text" />
                  <span>CLI 命令行协同示例</span>
                </span>
                <button
                  type="button"
                  onClick={() => void copy('cli', cliSnippet)}
                  className="h-6 px-2 rounded bg-studio-panel hover:bg-studio-hover border border-studio-border text-[11px] text-studio-secondary flex items-center gap-1"
                >
                  {copied === 'cli' ? <Check className="w-3 h-3 text-emerald-500" /> : <ClipboardCopy className="w-3 h-3" />}
                  <span>{copied === 'cli' ? '已复制' : '复制'}</span>
                </button>
              </div>
              <pre className="p-3 rounded-lg studio-code-block text-[10.5px] font-mono whitespace-pre-wrap break-words [overflow-wrap:anywhere] leading-relaxed">
                {cliSnippet}
              </pre>

              {/* Balanced Real-time Bi-directional Co-editing Guarantee Panel */}
              <div className="mt-auto rounded-lg bg-studio-panel border border-studio-border p-2.5 space-y-1.5">
                <div className="flex items-center gap-1.5 text-[11.5px] font-semibold text-studio-text">
                  <ShieldCheck className="w-3.5 h-3.5 text-emerald-500" />
                  <span>实时双向协同与安全保障</span>
                </div>
                <ul className="text-[11px] text-studio-secondary space-y-1 leading-relaxed list-disc pl-4">
                  <li>
                    桌面端运行时，MCP 与 CLI 自动发现 <span className="font-mono">~/.mangaflow/daemon.json</span> 并通过 Bearer Token 安全转发；桌面关闭时自动切换 Headless 模式直连磁盘。
                  </li>
                  <li>
                    AI 每次修改气泡、参数或重绘分格均通过 WebSocket 实时推送到画布，并自动进入统一撤销栈，随时按 <span className="font-mono font-semibold">Ctrl+Z</span> 一键撤销。
                  </li>
                </ul>
              </div>
            </div>
          </div>

          {/* Searchable & Categorized 22-Tool Catalog */}
          <div className="space-y-2.5">
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs font-semibold text-studio-text">
                统一命令总线目录 ({filteredTools.length} / {tools.length})
              </span>
              <div className="relative w-64">
                <Search className="w-3.5 h-3.5 text-studio-muted absolute left-2.5 top-1/2 -translate-y-1/2" />
                <input
                  type="text"
                  value={search}
                  onChange={(e) => setSearch(e.target.value)}
                  placeholder="搜索工具名、分类或中文描述…"
                  className="studio-input w-full h-8 pl-8 pr-2.5 text-xs"
                />
              </div>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-2">
              {filteredTools.map((tool) => {
                const meta = TOOL_META_ZH[tool.name] || {
                  cat: '工具',
                  badge: 'studio-badge-neutral',
                  zh: tool.description,
                };
                return (
                  <div
                    key={tool.name}
                    className="rounded-lg bg-studio-surface/75 border border-studio-border p-2.5 space-y-1"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-xs font-mono font-semibold studio-accent-text truncate">
                        {tool.name}
                      </span>
                      <span className={`text-[10px] px-1.5 py-0.5 rounded font-medium shrink-0 ${meta.badge}`}>
                        {meta.cat}
                      </span>
                    </div>
                    <p className="text-[11.5px] text-studio-text leading-snug">{meta.zh}</p>
                    <p className="text-[10.5px] text-studio-muted line-clamp-1">{tool.description}</p>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
