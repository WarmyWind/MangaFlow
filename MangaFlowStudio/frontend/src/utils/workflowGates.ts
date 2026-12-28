import type {
  GenreRecommendationItem,
  WorkflowGateId,
  WorkflowGuideResponse,
} from '../types/studio';

export interface CanonicalGateMeta {
  id: WorkflowGateId;
  title: string;
  shortLabel: string;
  description: string;
  checklistHint: string;
  reviewTarget: 'bible' | 'references' | 'storyboard' | 'canvas';
  reviewCtaLabel: string;
}

export const WORKFLOW_GATE_META: Record<string, CanonicalGateMeta> = {
  gate_1_scope: {
    id: 'gate_1_scope',
    title: '素材范围、页数与阅读形态',
    shortLabel: '素材与页数',
    description: '确认章节/原书页码区间、目标页数与翻页/条漫阅读形态',
    checklistHint: '核对素材范围、页数预算与翻页方向后再进入出图',
    reviewTarget: 'bible',
    reviewCtaLabel: '核对工程设定',
  },
  gate_2_style_model_lora: {
    id: 'gate_2_style_model_lora',
    title: '画风预设、基模架构与 LoRA 组合',
    shortLabel: '画风/模型/LoRA',
    description: '确认画风预设、底层架构（MOSS-Image / Anima）、LoRA 权重与商用字体',
    checklistHint: '确认已选画风预设、底模与 LoRA 组合符合预期',
    reviewTarget: 'bible',
    reviewCtaLabel: '核对画风与引擎',
  },
  gate_3_bible: {
    id: 'gate_3_bible',
    title: '人设与场景圣经文字定稿',
    shortLabel: '人设与场景圣经',
    description: '提取完角色与场景设定集后暂停，确认核心角色外貌、服装与场景氛围无偏离',
    checklistHint: '请核对主角性别、发型/服饰锚点与核心场景设定，避免后续批量返工',
    reviewTarget: 'bible',
    reviewCtaLabel: '前往人设与场景板核对',
  },
  gate_4_references: {
    id: 'gate_4_references',
    title: '角色与场景定妆参考图确认',
    shortLabel: '角色/场景定妆图',
    description: '生成三视图/定妆图后暂停，满意后再进入整本批量分格绘制',
    checklistHint: '请目视检查角色脸型、发色、服饰与主场景定妆图，确认无串角或崩坏',
    reviewTarget: 'references',
    reviewCtaLabel: '前往人设参考板核对',
  },
  gate_5_storyboard: {
    id: 'gate_5_storyboard',
    title: '分镜节奏与对白剧本快审',
    shortLabel: '分镜脚本与对白',
    description: '规划完多页分镜格数与对白脚本后暂停，确认剧情节奏与气泡文案',
    checklistHint: '请检查每页格数节奏、镜头景别与对白气泡文案是否准确流畅',
    reviewTarget: 'storyboard',
    reviewCtaLabel: '前往分镜墙快审',
  },
  gate_6_page1_anchor: {
    id: 'gate_6_page1_anchor',
    title: '第 1 页试片与主画风锚点确认',
    shortLabel: '第1页试片与主锚点',
    description: '完成第 1 页试片与主画风锁锚点后暂停（长篇 ≥ 6 页强烈推荐），满意再跑后续页',
    checklistHint: '请检查第 1 页成片画风、线条墨色、气泡排版与主画风锚点是否达到商业预期',
    reviewTarget: 'canvas',
    reviewCtaLabel: '前往画布核对第 1 页',
  },
};

export const PAUSABLE_GATE_IDS: WorkflowGateId[] = [
  'gate_3_bible',
  'gate_4_references',
  'gate_5_storyboard',
  'gate_6_page1_anchor',
];

export function getDefaultPauseGates(
  mode: 'novel2manga' | 'manga2manga',
  pages: number,
): WorkflowGateId[] {
  const out: WorkflowGateId[] = [];
  if (mode === 'novel2manga') {
    out.push('gate_3_bible', 'gate_4_references', 'gate_5_storyboard');
  }
  if (pages >= 6) {
    out.push('gate_6_page1_anchor');
  }
  return out;
}

export function requirementBadgeMeta(req?: string): { label: string; className: string } {
  switch (req) {
    case 'required':
      return { label: '必选确认', className: 'studio-badge-indigo' };
    case 'recommended':
      return { label: '建议确认', className: 'studio-badge-emerald' };
    case 'recommended_long':
      return { label: '长篇推荐(≥6页)', className: 'studio-badge-amber' };
    case 'optional':
      return { label: '可选', className: 'studio-badge-neutral' };
    case 'skip':
      return { label: '重绘可跳过', className: 'studio-badge-neutral opacity-75' };
    default:
      return { label: '可配置', className: 'studio-badge-neutral' };
  }
}

export const FALLBACK_GENRE_RECOMMENDATIONS: GenreRecommendationItem[] = [
  {
    genre_id: 'healing_scifi_watercolor',
    label: '温情科幻 / 治愈恋爱',
    mode: 'novel2manga',
    recommended_preset: 'healing_watercolor_moss',
    style_preset: 'watercolor_romance',
    architecture: 'moss_image',
    model: 'moss_image_sft_int8_convrot.safetensors',
    loras: [
      { name: 'Anime_Style_MOSS', weight: 0.38, reason: '稳住日漫角色五官与精致赛璐珞线稿' },
      { name: 'Emotional_Watercolor_Moss', weight: 0.42, reason: '赋予剧场绘本般温润透亮的水彩晕染光影' },
    ],
    expected_visual_effect: '剧场绘本级温润手绘水彩质感，柔和空气透视与清透人物光晕，极适合细腻情感与治愈科幻叙事。',
    best_for_examples: ['《电路之恋》', '都市治愈日常', '青春恋爱短篇'],
    alternative_choice: '若希望轮廓更锐利清爽，可将水彩 LoRA 降至 0.25 或切换「现代条漫全彩畅读」。',
  },
  {
    genre_id: 'urban_romance_webtoon',
    label: '现代都市 / 甜宠 / 校园全彩条漫',
    mode: 'novel2manga',
    recommended_preset: 'modern_webtoon_strip',
    style_preset: 'webtoon_full_color',
    architecture: 'moss_image',
    model: 'moss_image_sft_int8_convrot.safetensors',
    loras: [
      { name: 'Anime_Style_MOSS', weight: 0.40, reason: '清晰商业赛璐珞平涂与明快肤色层次，防止厚涂写实化' },
    ],
    expected_visual_effect: '高清晰明快商业全彩赛璐珞画风，肤色通透、服饰利落，完美契合手机滑屏条漫与甜宠校园群像。',
    best_for_examples: ['《微微一笑很倾城》', '现代校园群像', '都市甜宠连载'],
    alternative_choice: '若含古风游戏/异世界双线穿插，可改用「全彩动画精绘」兼顾古今服饰张力。',
  },
  {
    genre_id: 'wuxia_xianxia_fantasy',
    label: '古风武侠 / 仙侠奇幻全彩',
    mode: 'novel2manga',
    recommended_preset: 'guofeng_ink_wash',
    style_preset: 'full_color_anime',
    architecture: 'moss_image',
    model: 'moss_image_sft_int8_convrot.safetensors',
    loras: [
      { name: 'Colorful_Line_Art_MOSS', weight: 0.45, reason: '强化华丽彩线层次、衣袂飘逸感与法术流光' },
      { name: 'Anime_Style_MOSS', weight: 0.30, reason: '保持人物面容二次元精炼度与服饰一致性' },
    ],
    expected_visual_effect: '色彩瑰丽通透、线稿飘逸灵动，兼顾古风汉服纹理、江湖夜景氛围与奇幻技能特效张力。',
    best_for_examples: ['仙侠江湖名场面', '玄幻古风群像', '东方奇幻连载'],
    alternative_choice: '若追求淡雅留白宣纸意境，可切「国风清透水墨」预设并配合文楷/宋体字。',
  },
  {
    genre_id: 'shonen_action_bw',
    label: '热血少年 / 动作格斗黑白',
    mode: 'novel2manga',
    recommended_preset: 'shonen_bw_screentone',
    style_preset: 'monochrome_seinen',
    architecture: 'anima',
    model: 'oneObsessionBranch_matureAnimaV1.safetensors',
    loras: [],
    expected_visual_effect: '强对比 G 笔纯黑墨线 + 65LPI 出版级黑白网点 + 速度线冲击张力，还原日漫周刊连载手绘质感。',
    best_for_examples: ['《猛龙过江》', '热血武斗与冒险', '高频动作分镜'],
    alternative_choice: '若需要超长多人同框或复杂文字道具，可切换 MOSS-Image 黑白管线。',
  },
  {
    genre_id: 'cyberpunk_mystery_seinen',
    label: '暗黑悬疑 / 赛博青年黑白',
    mode: 'novel2manga',
    recommended_preset: 'cyber_scifi_cinematic',
    style_preset: 'monochrome_seinen',
    architecture: 'anima',
    model: 'oneObsessionBranch_matureAnimaV1.safetensors',
    loras: [],
    expected_visual_effect: '深沉明暗反差、硬朗建筑阴影与电影感大特写，突出冷峻压迫感与悬疑推理氛围。',
    best_for_examples: ['硬派推理侦探', '暗黑废土都市', '心理悬疑青年漫'],
    alternative_choice: '若偏好霓虹暗色全彩赛博视觉，可直接选用「赛博科幻霓虹漫」全彩模式。',
  },
  {
    genre_id: 'redraw_webcomic_to_anime',
    label: '潦草网漫 → 全彩商业精绘',
    mode: 'manga2manga',
    recommended_preset: 'cyber_scifi_cinematic',
    style_preset: 'full_color_anime',
    redraw_mode: 'webcomic_to_anime_color',
    architecture: 'moss_image',
    model: 'moss_image_sft_int8_convrot.safetensors',
    loras: [
      { name: 'Anime_Style_MOSS', weight: 0.18, reason: '轻权重提纯动画质感，同时忠实保留原版分镜灵魂与人物神态' },
    ],
    expected_visual_effect: '自动净化手绘拟声词与白边水印，将草稿级网漫升维为村田精绘/商业动画级全彩成片。',
    best_for_examples: ['《一拳超人》原作重制', '线稿草图精修上色', '老漫高清彩化'],
    alternative_choice: '若原漫线稿已非常工整，建议改选「黑白漫全彩上色」以更高忠实度保留原笔触。',
  },
  {
    genre_id: 'redraw_bw_to_color',
    label: '出版黑白漫 → 官方全彩上色',
    mode: 'manga2manga',
    recommended_preset: 'modern_webtoon_strip',
    style_preset: 'full_color_anime',
    redraw_mode: 'bw_to_full_color',
    architecture: 'moss_image',
    model: 'moss_image_sft_int8_convrot.safetensors',
    loras: [
      { name: 'Anime_Style_MOSS', weight: 0.22, reason: '精准对齐原版黑白墨线，输出自然通透的官方彩版上色' },
    ],
    expected_visual_effect: '1:1 忠实保留原书分格、镜头与笔触张力，仅注入商业动画级光影配色与全本色调锁。',
    best_for_examples: ['单行本 MOBI/CBZ 上色', '日漫名场面官方彩版', '忠实线稿彩化'],
    alternative_choice: '若仅想提升清晰度与网点锐度，可改选「经典黑白超清重制」。',
  },
];

export const FALLBACK_WORKFLOW_GUIDE: WorkflowGuideResponse = {
  ok: true,
  version: '2.1',
  default_policy: 'confirm_at_gates_unless_user_explicitly_opts_out',
  bypass_phrases: ['无需确认', '不用问我', '全自动', '直接出图', 'auto_approve'],
  workflows: {
    novel2manga: {
      label: '小说漫改 (Novel → Manga)',
      stages: ['范围确认', '人设与场景圣经', '定妆参考图', '分镜剧本', '逐页绘制与自动质检'],
      gates: [
        { id: 'gate_1_scope', title: '素材范围、页数与阅读形态', requirement: 'required', pause_after_stage: null },
        { id: 'gate_2_style_model_lora', title: '画风预设、基模架构与 LoRA 组合', requirement: 'required', pause_after_stage: null },
        { id: 'gate_3_bible', title: '角色人设与场景圣经文字定稿', requirement: 'required', pause_after_stage: 'bible' },
        { id: 'gate_4_references', title: '角色与场景定妆参考图确认', requirement: 'required', pause_after_stage: 'references' },
        { id: 'gate_5_storyboard', title: '分镜节奏与对白剧本快审', requirement: 'recommended', pause_after_stage: 'storyboard' },
        { id: 'gate_6_page1_anchor', title: '第 1 页试片与主画风锚点确认', requirement: 'recommended_long', pause_after_stage: 'page_1' },
      ],
    },
    manga2manga: {
      label: '漫画重绘 / 上色 (Manga → Manga)',
      stages: ['页码与重绘模式确认', '画风/模型确认', '原书去字净化', '逐页重绘与自动质检'],
      gates: [
        { id: 'gate_1_scope', title: '素材范围、页数与阅读形态', requirement: 'required', pause_after_stage: null },
        { id: 'gate_2_style_model_lora', title: '画风预设、基模架构与 LoRA 组合', requirement: 'required', pause_after_stage: null },
        { id: 'gate_3_bible', title: '角色人设与场景圣经文字定稿', requirement: 'optional', pause_after_stage: 'bible' },
        { id: 'gate_4_references', title: '角色与场景定妆参考图确认', requirement: 'optional', pause_after_stage: 'references' },
        { id: 'gate_5_storyboard', title: '分镜节奏与对白剧本快审', requirement: 'skip', pause_after_stage: 'storyboard' },
        { id: 'gate_6_page1_anchor', title: '第 1 页试片与主画风锚点确认', requirement: 'recommended_long', pause_after_stage: 'page_1' },
      ],
    },
  },
  genre_recommendations: FALLBACK_GENRE_RECOMMENDATIONS,
  agent_prompt_template_md: [
    '# MangaFlowStudio Agent 交互确认协议（顾问式推荐 + 关键节点确认）',
    '',
    '## 核心原则（严禁空白问卷！）',
    '- **默认策略**：除非用户在首条指令中明确说出「无需确认 / 不用问我 / 全自动 / 直接出图 / auto_approve」，否则必须在关键闸口暂停确认。',
    '- **硬性顾问式规范**：绝不扔给用户空白表单！每次确认前，Agent 必须先调 `catalog_models`、`pro_preset_list`、`workflow_guide`，结合题材主动给出：',
    '  - **方案 A（推荐）**：明确基模、LoRA 名称与权重、画风预设，并说明**为何契合题材 + 预期画面效果**；',
    '  - **方案 B（备选）**：提供 1–2 个不同质感的替代搭配；',
    '  - **一句回复示例**：例如「按 A 开跑」或「换 B，把水彩 LoRA 降到 0.30」。',
    '',
    '## 常见题材 → 模型 / LoRA / 画风推荐速查',
    '- **温情科幻 / 治愈恋爱**：`healing_watercolor_moss`（MOSS-Image + Anime LoRA 0.38 + Emotional_Watercolor_Moss 0.42）→ 剧场绘本温润手绘水彩质感',
    '- **现代都市 / 甜宠校园全彩**：`modern_webtoon_strip`（MOSS-Image + Anime LoRA 0.40）→ 清爽高清晰商业赛璐珞，适合手机滑屏条漫',
    '- **古风武侠 / 仙侠奇幻全彩**：`guofeng_ink_wash` / `full_color_anime`（MOSS-Image + Colorful_Line_Art_MOSS 0.45 + Anime LoRA 0.30）→ 华丽色彩层次与飘逸线稿',
    '- **热血少年 / 动作格斗黑白**：`shonen_bw_screentone`（Anima DiT + 纯正 65LPI 黑白网点）→ 强对比 G 笔墨线与速度线张力',
    '- **暗黑悬疑 / 赛博青年黑白**：`monochrome_seinen`（Anima / MOSS 黑白）→ 深沉明暗与电影感阴影',
    '- **潦草网漫全彩精绘**：`webcomic_to_anime_color`（MOSS Edit + Anime LoRA 0.18 + 自动清理拟声词）→ 保留原作灵魂同时升维商业动画质感',
    '- **出版黑白漫官方上色**：`bw_to_full_color`（MOSS Edit 精准对齐线稿）→ 忠实原作分格与笔触',
    '',
    '## 6 大确认闸口 & 示例卡片',
    '1. **Gate 1+2 事前总览（必选）**：提交「推荐方案 A + 备选方案 B + 预计耗时 + 暂停闸口列表」等待用户一句话确认。',
    '2. **Gate 3 人设与场景圣经（小说漫改必选）**：展示主角性别/发型/服装锚点与场景列表（示例：“女主改为短发、外套改深蓝”）。',
    '3. **Gate 4 定妆参考图（小说漫改必选）**：展示三视图预览，满意后再进入整本批量绘制。',
    '4. **Gate 5 分镜与对白快审（小说漫改建议）**：展示每页格数与核心台词节奏。',
    '5. **Gate 6 第 1 页试片与主锚点（≥ 6 页长篇推荐）**：展示第 1 页成片与 Style Lock 主锚点，确认后再渲染后续页。',
    '',
    '## MCP / REST 接口',
    '- 协议与题材推荐：`workflow_guide` / `GET /api/workbench/workflow/guide`（MCP Resource：`mangaflow://workflow/guide`）',
    '- 闸口状态与放行：`workflow_gate_status` / `workflow_gate_confirm` / `GET & POST /api/workbench/projects/{project_id}/workflow/gates`',
  ].join('\n'),
};
