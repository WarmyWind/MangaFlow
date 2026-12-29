"""Human-in-the-Loop (HIL) Confirmation Gates & Consultative Agent Protocol (R7).

Single source of truth shared by:
- Workbench REST API (`GET /api/workbench/workflow/guide`, `GET/POST .../workflow/gates`)
- Unified Command Bus (`workflow_guide`, `workflow_gate_status`, `workflow_gate_confirm`)
- MCP Server (`instructions` + `mangaflow://workflow/guide` resource)
- Workbench Job Manager (stage-level pause / confirm / resume lifecycle)
- Studio Generate Wizard & Live Progress Drawer UI
"""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any

from .project_service import (
    DEFAULT_ANIMA_MODEL,
    DEFAULT_MOSS_MODEL,
    _read_json,
    _resolve_project_dir,
    _write_json,
    load_workbench_meta,
)

PROTOCOL_VERSION = "2.1"
DEFAULT_POLICY = "confirm_at_gates_unless_user_explicitly_opts_out"

BYPASS_PHRASES: list[str] = [
    "无需确认",
    "不用确认",
    "直接生成",
    "全自动",
    "一键直出",
    "不要问我",
    "直接跑完",
    "直接出图",
    "auto_approve",
    "no confirmation",
    "skip confirmation",
    "fully automatic",
]

CONSULTATIVE_RULES: list[str] = [
    "严禁把空白表单直接甩给用户！每次在确认闸口向用户发问前，必须先根据素材题材与本机可用模型/LoRA，主动拟好 (A) 推荐方案 + (B) 1–2 个风格备选 + 已填好的具体示例。",
    "推荐方案必须讲清三件事：选用的基模架构与模型、具体 LoRA 名称/权重及各自起什么视觉作用、预计成片画面会呈现什么效果（参考同类作品气质）。",
    "给出一步拍板式回复引导（例如：'回复「按A开工」即可启动，或回复「换B，把水彩权重降到 0.3」'），降低用户决策负担。",
    "先读取 mangaflow://workflow/guide（含 genre_recommendations）并调用 style_template_list / catalog_models / studio_doctor 确认 12 套内置画风模板、自定义画风模板与本机真实已装模型/LoRA，优先推荐最契合题材的画风模板 ID 与可选下载升级项。",
]

# Curated Genre -> Preset / Architecture / Model / LoRA / Visual Effect Matrix
GENRE_RECOMMENDATIONS: list[dict[str, Any]] = [
    {
        "genre_id": "healing_scifi_watercolor",
        "mode": "novel2manga",
        "label": "温情科幻 / 治愈恋爱",
        "short_chip": "治愈温情",
        "recommended_preset": "healing_watercolor_moss",
        "style_template_id": "healing_watercolor_moss",
        "style_preset": "watercolor_shojo",
        "reading_format": "page_r2l",
        "architecture": "moss_image",
        "model": DEFAULT_MOSS_MODEL,
        "loras": [
            {
                "name": r"MOSS\Style\MOSS-Image-Anime-LoRA.safetensors",
                "weight": 0.38,
                "reason": "稳固纯正二维日漫线稿与赛璐珞五官结构，杜绝 3D 塑料感与写实漂移",
                "purpose": "稳固纯正二维日漫线稿与赛璐珞五官结构，杜绝 3D 塑料感与写实漂移",
            },
            {
                "name": r"MOSS\Style\Emotional_Watercolor_Moss.safetensors",
                "weight": 0.42,
                "reason": "注入柔和手绘水彩纸纹、暖橘/靛蓝氛围光晕与情绪留白层次",
                "purpose": "注入柔和手绘水彩纸纹、暖橘/靛蓝氛围光晕与情绪留白层次",
            },
        ],
        "expected_visual_effect": "剧场版动画绘本般的温润手绘水彩质感：人物五官干净清透、线条克制，背景经 BiRefNet 自动降细节柔和虚化，雨夜灯光与情感特写氛围拉满。",
        "best_for_examples": [
            "《雨夜电车的旧发条》类温情科幻 / 机械少女羁绊",
            "《紫罗兰永恒花园》《夏目友人帐》式治愈日常与细腻恋爱",
            "需要强情绪光影和电影绘本感的短中篇小说漫改",
        ],
        "alternative_choice": {
            "label": "备选 B：高清晰现代全彩条漫（modern_webtoon_strip）",
            "preset": "modern_webtoon_strip",
            "architecture": "moss_image",
            "diff": "去掉水彩 LoRA、只保留 Anime LoRA 0.42 并改为左到右横排条漫，线条更锐利、色彩更明快，适合手机竖屏滑读。",
            "summary": "备选 B（modern_webtoon_strip）：去掉水彩 LoRA、仅保留 Anime LoRA 0.42 并改为横排条漫，线条更锐利明快，适合手机竖屏滑读。",
        },
        "why_recommended": "温情科幻与治愈恋爱最怕过度写实或线条生硬；MOSS-Image + 低权重 Anime LoRA(0.38) + 情感水彩 LoRA(0.42) 能在高角色一致性与温润手绘气息间取得黄金平衡。",
    },
    {
        "genre_id": "urban_romance_webtoon",
        "mode": "novel2manga",
        "label": "现代都市 / 甜宠 / 校园全彩条漫",
        "short_chip": "都市条漫",
        "recommended_preset": "modern_webtoon_strip",
        "style_template_id": "modern_webtoon_strip",
        "style_preset": "webtoon_color",
        "reading_format": "webtoon_strip",
        "architecture": "moss_image",
        "model": DEFAULT_MOSS_MODEL,
        "loras": [
            {
                "name": r"MOSS\Style\MOSS-Image-Anime-LoRA.safetensors",
                "weight": 0.42,
                "reason": "强化现代商业赛璐珞高光、清爽衣褶与高颜值动漫角色面部辨识度",
                "purpose": "强化现代商业赛璐珞高光、清爽衣褶与高颜值动漫角色面部辨识度",
            }
        ],
        "expected_visual_effect": "高清晰商业全彩赛璐珞条漫：通透明亮肤色、利落现代服饰、横排大字号避脸气泡，成稿可直接一键导出 800px 手机长图连载。",
        "best_for_examples": [
            "现代都市甜宠、校园恋爱、职场轻喜剧",
            "重生逆袭、大女主爽文等快节奏手机条漫连载",
            "面向快看/哔哩哔哩漫画/小红书竖屏滑读的作品",
        ],
        "alternative_choice": {
            "label": "备选 B：日漫治愈水彩页漫（healing_watercolor_moss）",
            "preset": "healing_watercolor_moss",
            "architecture": "moss_image",
            "diff": "叠加 Emotional_Watercolor_Moss 0.30–0.42 并改为传统右翻竖排页漫，氛围更柔美文艺、更像实体出版单行本。",
            "summary": "备选 B（healing_watercolor_moss）：叠加 Emotional_Watercolor_Moss 0.30–0.42 并改右翻竖排页漫，氛围更柔美文艺、像实体出版单行本。",
        },
        "why_recommended": "都市甜宠与校园题材看重角色颜值、清爽肤色与手机端阅读效率，MOSS-Image 单挂 Anime LoRA 0.42 画面最干净透亮且无水彩晕染干扰。",
    },
    {
        "genre_id": "wuxia_xianxia_fantasy",
        "mode": "novel2manga",
        "label": "古风武侠 / 仙侠奇幻全彩",
        "short_chip": "古风仙侠",
        "recommended_preset": "guofeng_ink_wash",
        "style_template_id": "guofeng_ink_wash",
        "style_preset": "full_color_anime",
        "reading_format": "page_r2l",
        "architecture": "moss_image",
        "model": DEFAULT_MOSS_MODEL,
        "loras": [
            {
                "name": r"MOSS\Style\Colorful_Line_Art_MOSS.safetensors",
                "weight": 0.45,
                "reason": "勾勒飘逸灵动的彩色线稿与汉服/仙侠衣袂细节，提升古风华丽色彩层次",
                "purpose": "勾勒飘逸灵动的彩色线稿与汉服/仙侠衣袂细节，提升古风华丽色彩层次",
            },
            {
                "name": r"MOSS\Style\MOSS-Image-Anime-LoRA.safetensors",
                "weight": 0.35,
                "reason": "统一古风动漫角色比例与精致眉眼，避免多人同框时画风退化",
                "purpose": "统一古风动漫角色比例与精致眉眼，避免多人同框时画风退化",
            },
        ],
        "expected_visual_effect": "华丽清透的东方彩绘线稿质感：衣袂飘逸、亭台山雾层次分明、色彩艳而不俗；搭配「霞鹜文楷」书卷对白字体，国风韵味浑然天成。",
        "best_for_examples": [
            "古风武侠、修仙宗门、东方奇幻志怪小说",
            "宫廷权谋、国风恋爱与古典山水意境题材",
            "注重华服纹样、剑气光效与留白意境的全彩连载",
        ],
        "alternative_choice": {
            "label": "备选 B：写意清透水墨风（将 Colorful_Line_Art 换为 Emotional_Watercolor_Moss 0.45）",
            "preset": "guofeng_ink_wash",
            "architecture": "moss_image",
            "diff": "降低高饱和彩线感，增强宣纸晕染与淡雅水墨留白，更偏向《镖人》文戏或淡彩丹青绘本风格。",
            "summary": "备选 B（写意清透水墨）：将 Colorful_Line_Art 换为 Emotional_Watercolor_Moss 0.45，增强宣纸晕染与淡雅水墨留白。",
        },
        "why_recommended": "古风仙侠既需要精致衣饰线条又需要绚丽灵气色彩，MOSS-Image 搭配 Colorful_Line_Art_MOSS(0.45) + Anime LoRA(0.35) 能同时兼顾飘逸线稿与通透色层。",
    },
    {
        "genre_id": "shonen_action_bw",
        "mode": "novel2manga",
        "label": "热血少年 / 动作格斗黑白",
        "short_chip": "热血黑白",
        "recommended_preset": "shonen_bw_screentone",
        "style_template_id": "shonen_bw_screentone",
        "style_preset": "shonen_action_ink",
        "reading_format": "page_r2l",
        "architecture": "anima",
        "model": DEFAULT_ANIMA_MODEL,
        "loras": [],
        "expected_visual_effect": "Jump 周刊级纯正黑白网点漫画：锐利强对比 G 笔墨线、爆发力十足的速度线与跨格冲击，后处理一键叠加 65LPI 商业灰阶网点，出图速度快且零色彩漂移。",
        "best_for_examples": [
            "热血少年冒险、格斗竞技、校园社团燃向故事",
            "《夏末天台的第七张谱》《一拳超人》《海贼王》式动感分镜",
            "希望快速多页连载、追求纯正黑白纸媒出版质感的创作者",
        ],
        "alternative_choice": {
            "label": "备选 B：全彩剧场版热血漫（MOSS-Image + Anime LoRA 0.42）",
            "preset": "cyber_scifi_cinematic",
            "architecture": "moss_image",
            "diff": "切换全彩模式并保留主体破框张力，适合需要炫目招式特效与彩页视觉冲击的场景。",
            "summary": "备选 B（全彩热血漫）：切 MOSS-Image + Anime LoRA 0.42 并保留主体破框张力，适合炫目招式特效与彩页冲击。",
        },
        "why_recommended": "纯黑白漫画用 Anima 原生 DiT 引擎无需额外风格 LoRA 即可产出极锐利 G 笔墨线与高反差阴影，推理更快、显存更省，配合 65LPI 网点后处理即达日漫单行本水准。",
    },
    {
        "genre_id": "cyberpunk_mystery_seinen",
        "mode": "novel2manga",
        "label": "暗黑悬疑 / 赛博青年黑白",
        "short_chip": "赛博悬疑",
        "recommended_preset": "cyber_scifi_cinematic",
        "style_template_id": "dark_cyberpunk_neon",
        "style_preset": "monochrome_seinen",
        "reading_format": "page_r2l",
        "architecture": "anima",
        "model": DEFAULT_ANIMA_MODEL,
        "loras": [],
        "expected_visual_effect": "深沉冷峻的青年漫画明暗层次：大面积浓重压黑阴影、电影感冷冽构图与精密建筑/机械细节，悬疑压迫感与硬派叙事张力十足。",
        "best_for_examples": [
            "暗黑推理悬疑、硬派青年漫、克苏鲁/末世生存",
            "赛博朋克义体侦探、雨夜雾港钟楼类冷峻题材",
            "强调心理暗影与黑白电影布光（Noir）的高级质感作品",
        ],
        "alternative_choice": {
            "label": "备选 B：90s 赛博科幻霓虹全彩（MOSS-Image + retro-scifi-90s-anime LoRA 0.60）",
            "preset": "cyber_scifi_cinematic",
            "architecture": "moss_image",
            "diff": "升级为《攻壳机动队 / 阿基拉》式冷暖霓虹宽银幕全彩电影感，适合想要强烈霓虹赛博光影的用户。",
            "summary": "备选 B（90s 赛博霓虹全彩）：切 MOSS-Image + retro-scifi-90s-anime LoRA 0.60，升级为冷暖霓虹宽银幕全彩电影感。",
        },
        "why_recommended": "暗黑悬疑与赛博青年题材的核心在剪影压黑与写实比例：Anima + monochrome_seinen 提供极稳的电影感黑白明暗；若想要霓虹彩稿可一键切 MOSS + 90s 复古科幻 LoRA。",
    },
    {
        "genre_id": "redraw_webcomic_to_anime",
        "mode": "manga2manga",
        "label": "潦草网漫 → 全彩商业精绘",
        "short_chip": "网漫精绘",
        "recommended_preset": "webcomic_to_anime_color",
        "redraw_mode": "webcomic_to_anime_color",
        "style_preset": "full_color_anime",
        "reading_format": "page_r2l",
        "architecture": "moss_image",
        "model": DEFAULT_MOSS_MODEL,
        "loras": [
            {
                "name": r"MOSS\Style\MOSS-Image-Anime-LoRA-ComfyUI.safetensors",
                "weight": 0.18,
                "reason": "低权重(0.18)在充分保留原作构图灵魂的同时，将简笔草稿升维为商业级动画精绘与干净赛璐珞上色",
                "purpose": "低权重(0.18)在充分保留原作构图灵魂的同时，将简笔草稿升维为商业级动画精绘与干净赛璐珞上色",
            }
        ],
        "expected_visual_effect": "村田级全彩商业重绘效果：忠实保留原作经典分镜节奏与动作张力，同时全面重构人物解剖、服饰褶皱与电影光影，并自动无痕清理原作手绘拟声词/角标。",
        "best_for_examples": [
            "ONE 原作《一拳超人》等简笔草稿网漫的商业全彩精绘",
            "个人手绘铅笔草稿/分镜线稿一键升维成品彩漫",
            "需要重绘同时保持原作人物站位与情绪张力的同人/重制项目",
        ],
        "alternative_choice": {
            "label": "备选 B：经典黑白高清网点重绘（bw_remaster_hd）",
            "preset": "bw_remaster_hd",
            "architecture": "moss_image",
            "diff": "保持纯黑白单行本形态，专注清理噪点、重绘锐利 G 笔线稿与 65LPI 商业网点。",
            "summary": "备选 B（bw_remaster_hd）：保持纯黑白单行本形态，专注清理噪点、重绘锐利 G 笔线稿与 65LPI 商业网点。",
        },
        "why_recommended": "草稿漫精绘最忌 LoRA 权重过高导致脱离原作分镜或画面过曝；MOSS Edit + Anime LoRA 0.18 搭配内置源图净化与拟声词无痕清除，已在多部实测中达成 VQA 100 / 0 P0 缺陷。",
    },
    {
        "genre_id": "redraw_bw_to_color",
        "mode": "manga2manga",
        "label": "出版黑白漫 → 官方全彩上色",
        "short_chip": "黑白上色",
        "recommended_preset": "bw_to_full_color",
        "redraw_mode": "bw_to_full_color",
        "style_preset": "full_color_anime",
        "reading_format": "page_r2l",
        "architecture": "moss_image",
        "model": DEFAULT_MOSS_MODEL,
        "loras": [
            {
                "name": r"MOSS\Style\MOSS-Image-Anime-LoRA.safetensors",
                "weight": 0.36,
                "reason": "紧锁原作精细线稿与分格结构，注入通透统一的官方全彩版赛璐珞色温与环境光影",
                "purpose": "紧锁原作精细线稿与分格结构，注入通透统一的官方全彩版赛璐珞色温与环境光影",
            }
        ],
        "expected_visual_effect": "官方全彩版单行本观感：人物表情、笔触和分格 100% 忠实原作，全页自动统一冷暖色温与深邃暗部阴影，无溢出糊线、无残留网点脏斑。",
        "best_for_examples": [
            "已完成精细墨线的出版黑白漫画官方全彩化",
            "老连载经典章节高清彩页重制与收藏版输出",
            "希望高保真（fidelity=0.75）只上色不改动原作构图的场景",
        ],
        "alternative_choice": {
            "label": "备选 B：跨次元 2D 风格重构（style_transfer_2d，Anime LoRA 0.48）",
            "preset": "style_transfer_2d",
            "architecture": "moss_image",
            "diff": "如果原漫是 3D 截图、美漫厚涂或风格杂乱的混合素材，改用 style_transfer_2d 可统一转化为纯正二维手绘日漫。",
            "summary": "备选 B（style_transfer_2d，Anime LoRA 0.48）：适合 3D 截图、美漫厚涂或风格混杂的素材，统一转化为纯正二维手绘日漫。",
        },
        "why_recommended": "出版黑白漫本身线稿已足够优秀，使用 MOSS Edit + Anime LoRA 0.36 与高忠实度（preserve 布局）可在零跑型前提下给出通透自然的官方上色效果。",
    },
]

# Canonical 6 Confirmation Gates (locked shared contract across backend, MCP, CLI & Frontend)
CANONICAL_GATES: list[dict[str, Any]] = [
    {
        "id": "gate_1_scope",
        "order": 1,
        "title": "素材范围、页数与阅读形态",
        "short_label": "范围与页数",
        "stage": "preflight",
        "pause_supported": False,
        "action_surface": "wizard",
        "requirement_by_mode": {
            "novel2manga": "required",
            "manga2manga": "required",
        },
        "summary": "开工前确认素材文件/章节区间、目标页数、翻页方向（右翻竖排 RTL / 条漫 LTR）与输出语言，并结合题材给出推荐页数与节奏示例。",
        "confirm_items": [
            "小说章节/字数截取区间 或 原作漫画起止页码区间",
            "目标生成页数与每页推荐格数（3–5 格 / 商业节奏 300–450 字/页）",
            "阅读形态（传统日漫右翻竖排 RTL / 手机条漫 / 横排多语版）与目标语言",
        ],
    },
    {
        "id": "gate_2_style_model_lora",
        "order": 2,
        "title": "画风预设、基模架构与 LoRA 组合",
        "short_label": "画风与模型",
        "stage": "preflight",
        "pause_supported": False,
        "action_surface": "wizard",
        "requirement_by_mode": {
            "novel2manga": "required",
            "manga2manga": "required",
        },
        "summary": "在消耗 GPU 显存前主动推荐最契合题材的画风预设、基模架构（MOSS-Image / Anima / 云端 API）、LoRA 组合与权重、预期画面效果及 1–2 个风格备选。",
        "confirm_items": [
            "推荐首选方案（A）与 1–2 个备选风格（B/C），说明题材契合理由与预期成片效果",
            "渲染引擎与基模架构（本地 ComfyUI MOSS-Image / Anima / 外部生图 API）",
            "自动匹配的风格 LoRA 名称、权重及各自视觉作用（核对本机已安装状态）",
            "BiRefNet 背景降细节、自动质量门禁自愈与三合一商用免版权中文字体方案",
        ],
    },
    {
        "id": "gate_3_bible",
        "order": 3,
        "title": "角色人设与场景圣经文字定稿",
        "short_label": "人设与场景圣经",
        "stage": "bible",
        "pause_supported": True,
        "action_surface": "characters",
        "requirement_by_mode": {
            "novel2manga": "required",
            "manga2manga": "optional",
        },
        "summary": "生成设定图前确认角色名单、性别/年龄、发型服装视觉锚点、跨世界变装与核心场景设定（并清理易漂移微细节）。",
        "confirm_items": [
            "主要角色名单（排除误提取别名/路人词）、性别与年龄外观",
            "发型、瞳色、标志性服饰与多世界/阶段变装（state_variants）",
            "核心场景列表与主光影基调（室内/室外/昼夜），以及 characters_drift_lint 体检建议",
        ],
    },
    {
        "id": "gate_4_references",
        "order": 4,
        "title": "角色与场景定妆参考图确认",
        "short_label": "角色/场景定妆图",
        "stage": "references",
        "pause_supported": True,
        "action_surface": "characters",
        "requirement_by_mode": {
            "novel2manga": "required",
            "manga2manga": "optional",
        },
        "summary": "正文批量绘制前验收角色三视图与场景设定图；此时改脸/换衣成本最低，避免整本返工。",
        "confirm_items": [
            "主角与配角三视图的颜值、五官辨识度、发型与服饰颜色是否符合预期",
            "角色设定图与场景设定图画风介质是否统一（无 3D/厚涂与 2D 赛璐璐割裂）",
            "是否需要复用已有「人设模板库」角色或重绘某张不满意的定妆图",
        ],
    },
    {
        "id": "gate_5_storyboard",
        "order": 5,
        "title": "分镜节奏与对白剧本快审",
        "short_label": "分镜脚本快审",
        "stage": "storyboard",
        "pause_supported": True,
        "action_surface": "storyboard",
        "requirement_by_mode": {
            "novel2manga": "recommended",
            "manga2manga": "skip",
        },
        "summary": "进入逐格烧卡绘制前快速审阅每页格数、关键爆点、镜头景别与中文对白/旁白归属。",
        "confirm_items": [
            "每页剧情推进与高潮翻页爆点分布，是否包含足够呼吸留白格",
            "对白气泡与旁白框文字归属是否正确、台词长度是否适合竖排排版",
            "每格出场角色（character_ids）与场景（location_id）是否匹配剧情",
        ],
    },
    {
        "id": "gate_6_page1_anchor",
        "order": 6,
        "title": "第 1 页试片与主画风锚点确认",
        "short_label": "第1页试片与锚点",
        "stage": "page1_anchor",
        "pause_supported": True,
        "action_surface": "canvas",
        "requirement_by_mode": {
            "novel2manga": "recommended_long",
            "manga2manga": "recommended_long",
        },
        "summary": "长篇（>= 6 页）先跑完第 1 页试片并验收自动锁定的 512px 主画风锚点，确认画风与人物稳定后再批量渲染剩余页面。",
        "confirm_items": [
            "第 1 页整体线条、色彩氛围、角色长相与气泡排版是否达到预期",
            "自动选定的 Master Style Anchor（512px 主画风锚点格）是否画风纯正、无分屏/无烤字",
            "确认无误后放行第 2..N 页全自动批量绘制与质量门禁自愈",
        ],
    },
]

CANONICAL_GATE_MAP: dict[str, dict[str, Any]] = {g["id"]: g for g in CANONICAL_GATES}
PAUSABLE_GATE_IDS: tuple[str, ...] = tuple(g["id"] for g in CANONICAL_GATES if g["pause_supported"])
ALL_GATE_IDS: tuple[str, ...] = tuple(g["id"] for g in CANONICAL_GATES)

_WORKFLOW_STAGES: dict[str, list[dict[str, Any]]] = {
    "novel2manga": [
        {"id": "preflight", "label": "开拍前咨询推荐与确认（素材/页数/画风/模型/LoRA）", "gates": ["gate_1_scope", "gate_2_style_model_lora"]},
        {"id": "bible", "label": "角色人设与场景圣经提炼", "gates": ["gate_3_bible"]},
        {"id": "references", "label": "角色与场景定妆参考图生成", "gates": ["gate_4_references"]},
        {"id": "storyboard", "label": "多边形分镜与对白脚本编排", "gates": ["gate_5_storyboard"]},
        {"id": "page1_anchor", "label": "第 1 页试片与 Style Lock v2 主画风锚定", "gates": ["gate_6_page1_anchor"]},
        {"id": "render_and_gate", "label": "全本渲染 + 0显存商业精修 + 自动质量门禁自愈 + 导出", "gates": []},
    ],
    "manga2manga": [
        {"id": "preflight", "label": "开拍前咨询推荐与确认（原漫切片/重绘模式/画风/模型/LoRA）", "gates": ["gate_1_scope", "gate_2_style_model_lora"]},
        {"id": "bible", "label": "可选：原作角色/术语表核对", "gates": ["gate_3_bible"]},
        {"id": "references", "label": "可选：跨话角色定妆参考表确认", "gates": ["gate_4_references"]},
        {"id": "page1_anchor", "label": "第 1 页重绘试片与主画风锚定（>= 6 页推荐）", "gates": ["gate_6_page1_anchor"]},
        {"id": "render_and_gate", "label": "源图净化 + 批量重绘 + 自动质量门禁自愈 + 对照原漫导出", "gates": []},
    ],
}


def normalize_workflow_mode(mode: str | None) -> str:
    raw = str(mode or "novel2manga").strip().lower()
    if raw in ("manga2manga", "comic_to_manga", "redraw"):
        return "manga2manga"
    return "novel2manga"


def default_pause_gates_for(mode: str, *, pages: int = 4) -> list[str]:
    """Return smart default pausable confirmation gates for a workflow mode & page count."""
    norm_mode = normalize_workflow_mode(mode)
    p_cnt = max(1, int(pages or 4))
    out: list[str] = []
    for g in CANONICAL_GATES:
        if not g["pause_supported"]:
            continue
        req = g["requirement_by_mode"].get(norm_mode, "optional")
        if req in ("required", "recommended"):
            out.append(g["id"])
        elif req == "recommended_long" and p_cnt >= 6:
            out.append(g["id"])
    return out


def _detect_local_loras() -> list[str]:
    """Fast local ComfyUI LoRA directory scan (returns [] safely if unconfigured)."""
    try:
        from .lora_hub import scan_installed_loras

        installed = scan_installed_loras()
        return list(installed.values())
    except Exception:
        return []


def _match_local_lora(requested: str, available: list[str]) -> str | None:
    if not requested or not available:
        return None
    try:
        from mangaflow.providers.comfyui import resolve_comfyui_lora_name

        resolved = resolve_comfyui_lora_name(requested, available)
        if resolved:
            return resolved
    except Exception:
        pass
    req_norm = requested.replace("\\", "/").strip().lower()
    req_base = req_norm.rsplit("/", 1)[-1]
    for item in available:
        it_norm = str(item).replace("\\", "/").strip().lower()
        if it_norm == req_norm or it_norm.rsplit("/", 1)[-1] == req_base:
            return str(item)
    return None


def build_genre_recommendations(
    *,
    mode: str = "all",
    installed_loras: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Return curated genre -> preset/model/LoRA/effect recommendations enriched with local LoRA status."""
    mode_raw = str(mode or "all").strip().lower()
    available = list(installed_loras) if installed_loras is not None else _detect_local_loras()
    has_scan = len(available) > 0

    out: list[dict[str, Any]] = []
    for entry in GENRE_RECOMMENDATIONS:
        if mode_raw in ("novel2manga", "manga2manga") and entry["mode"] != mode_raw:
            continue
        item = copy.deepcopy(entry)
        enriched_loras: list[dict[str, Any]] = []
        for lora in item.get("loras") or []:
            l_copy = dict(lora)
            if has_scan:
                matched = _match_local_lora(str(l_copy.get("name") or ""), available)
                l_copy["installed"] = matched is not None
                if matched is not None:
                    l_copy["resolved_name"] = matched
            else:
                l_copy["installed"] = None
            enriched_loras.append(l_copy)
        item["loras"] = enriched_loras
        out.append(item)
    return out


def _gates_for_mode(mode: str, *, pages: int = 4) -> list[dict[str, Any]]:
    norm_mode = normalize_workflow_mode(mode)
    p_cnt = max(1, int(pages or 4))
    default_paused = set(default_pause_gates_for(norm_mode, pages=p_cnt))
    result: list[dict[str, Any]] = []
    for g in CANONICAL_GATES:
        req = g["requirement_by_mode"].get(norm_mode, "optional")
        active_by_default = (req in ("required", "recommended")) or (req == "recommended_long" and p_cnt >= 6)
        item = {
            "id": g["id"],
            "order": g["order"],
            "title": g["title"],
            "short_label": g["short_label"],
            "stage": g["stage"],
            "pause_after_stage": g["stage"] if g["pause_supported"] else None,
            "requirement": req,
            "pause_supported": bool(g["pause_supported"]),
            "default_enabled": bool(active_by_default),
            "default_pause": g["id"] in default_paused,
            "default_paused": g["id"] in default_paused,
            "action_surface": g["action_surface"],
            "summary": g["summary"],
            "description": g["summary"],
            "confirm_items": list(g["confirm_items"]),
            "items_to_confirm": list(g["confirm_items"]),
        }
        result.append(item)
    return result


def render_agent_prompt_template_md(*, mode: str = "all", pages: int = 4) -> str:
    """Render a ready-to-paste Chinese Markdown Agent Interaction Template with consultative recommendations & concrete filled-in examples."""
    p_cnt = max(1, int(pages or 4))
    mode_norm = str(mode or "all").strip().lower()
    mode_hint = (
        "小说转漫画 (`novel2manga`)"
        if mode_norm == "novel2manga"
        else ("原作漫画重绘 (`manga2manga`)" if mode_norm == "manga2manga" else "小说转漫画 (`novel2manga`) & 原作漫画重绘 (`manga2manga`)")
    )
    gate6_line = " / 第1页试片与主画风锚点" if p_cnt >= 6 else "（>=6页自动加第1页试片）"
    return (
        f"# MangaFlowStudio AI Agent 咨询式交互确认协议模板（v{PROTOCOL_VERSION}）\n\n"
        f"> 适用流程：{mode_hint}｜默认策略：**关键创作闸口逐级确认 + 主动给推荐与示例（除非用户明确声明无需确认）**\n\n"
        "## 核心铁律（必须严格遵守）\n\n"
        "1. **默认开启关键节点确认**：当你代表用户通过 MangaFlowStudio（MCP / CLI / REST）创作漫画时，在消耗 GPU 批量出图前，必须先按下方确认闸口向用户展示「咨询式确认卡」，等待用户拍板后再推进下一步。\n"
        "2. **显式免确认豁免规则（Bypass Rule）**：**仅当**用户在首轮或中途明确表达免确认意图（如：`无需确认`、`不用确认`、`全自动`、`一键直出`、`直接跑完`、`auto_approve`）时，才跳过闸口确认，直接全自动执行到底并交付成品。\n"
        "3. **硬性咨询推荐原则（严禁甩空白表单！）**：在每一个确认闸口（尤其是 Gate 1+2），**绝对不能把空白参数表丢给用户自己填！**你必须先根据素材题材与 `catalog_models` / `workflow_guide` 返回的 `genre_recommendations`，主动给出：\n"
        "   - **(A) 首选推荐方案**：写清为什么该基模架构、具体模型、LoRA 名称与权重适合本题材，以及成片预计呈现什么视觉效果；\n"
        "   - **(B) 1–2 个风格备选**：说明与 A 的画风差异和微调思路；\n"
        "   - **已填好的具体示例卡片**：让用户只需回复「按 A 开工」或「换 B，把水彩权重降到 0.3」即可一步决策。\n"
        "4. **先体检再汇报 + 持久化闸口状态**：开工前先读取 `mangaflow://workflow/guide` 与 `catalog_models` / `studio_doctor` 核对本机已装模型、LoRA 与显存；创建项目后用 `workflow_gate_status` / `workflow_gate_confirm` 同步记录每步确认，桌面工作台画布与进度抽屉会实时联动。\n\n"
        "---\n\n"
        "## 题材 → 模型 / LoRA / 画风速查推荐表\n\n"
        "| 作品题材 / 场景 | 推荐预设 / 重绘模式 | 基模架构 | 推荐 LoRA 与权重（作用说明） | 预期成片视觉效果 |\n"
        "| :--- | :--- | :--- | :--- | :--- |\n"
        "| 温情科幻 / 治愈恋爱 | `healing_watercolor_moss` | MOSS-Image | `MOSS-Image-Anime-LoRA` (0.38 稳固二维线稿五官) + `Emotional_Watercolor_Moss` (0.42 注入柔美水彩氛围) | 剧场版绘本温润手绘水彩，人物精致、背景柔和留白 |\n"
        "| 现代都市 / 甜宠 / 校园条漫 | `modern_webtoon_strip` | MOSS-Image | `MOSS-Image-Anime-LoRA` (0.42 高清赛璐珞肤色与清爽服饰) | 通透明亮全彩商业条漫，横排大字号，适合手机滑屏 |\n"
        "| 古风武侠 / 仙侠奇幻全彩 | `guofeng_ink_wash` / `full_color_anime` | MOSS-Image | `Colorful_Line_Art_MOSS` (0.45 飘逸彩色线稿) + `MOSS-Image-Anime-LoRA` (0.35 统一人物比例) | 华丽清透东方彩绘层次，衣袂飘逸、搭配霞鹜文楷古风字 |\n"
        "| 热血少年 / 动作格斗黑白 | `shonen_bw_screentone` | Anima | 无需额外 LoRA（原生纯正黑白墨线 + 65LPI 网点后处理） | Jump 连载级强对比 G 笔墨线与速度线张力，出图最快 |\n"
        "| 暗黑悬疑 / 赛博青年黑白 | `monochrome_seinen`（彩版 `cyber_scifi_cinematic`） | Anima / MOSS | 黑白零 LoRA；霓虹彩版可选 `retro-scifi-90s-anime` (0.60) | 深沉冷峻电影感明暗阴影，或 90s 复古赛博霓虹质感 |\n"
        "| 潦草网漫 → 全彩精绘 | `webcomic_to_anime_color` | MOSS Edit | `MOSS-Image-Anime-LoRA-ComfyUI` (0.18 轻度升维不丢原作灵魂) | 村田级全彩重绘，重构解剖光影并自动清理手绘拟声词 |\n"
        "| 出版黑白漫 → 官方上色 | `bw_to_full_color` | MOSS Edit | `MOSS-Image-Anime-LoRA` (0.36 紧锁原线稿通透上色) | 100% 忠实原作分格与表情，官方全彩单行本色温统一 |\n\n"
        "---\n\n"
        "## 六大确认闸口与「已填好示例」确认卡模板\n\n"
        "### 闸口 1 + 2（开工前必问 · 零显存）：题材咨询推荐 + 范围/画风/模型/LoRA 确认\n\n"
        "**示例 A（小说转漫画 — 温情科幻题材，直接照此风格替用户填好具体建议）**：\n\n"
        "```markdown\n"
        "【开拍前方案推荐与确认（Gate 1 + Gate 2）】\n"
        "我已读取你的小说《雨夜电车的旧发条》（共 1,420 字，属温情科幻治愈题材）并核对了本机 ComfyUI 模型与 LoRA，为你拟好以下方案：\n\n"
        "■ 推荐首选（方案 A · 最契合本题材）：\n"
        "- 范围与规模：全文适配 4 页（每页 4 格，商业节奏约 355 字/页），传统日漫右翻竖排 RTL，中文对白\n"
        "- 画风预设：`healing_watercolor_moss`（日漫治愈全彩手绘水彩）\n"
        "- 基模与模型：ComfyUI `moss_image`（`moss_image_bf16.safetensors`，角色跨格一致性最强）\n"
        "- LoRA 组合与作用：\n"
        "  1) `MOSS\\Style\\MOSS-Image-Anime-LoRA.safetensors`（权重 0.38）→ 锁定干净二维动漫线稿与五官，杜绝塑料感\n"
        "  2) `MOSS\\Style\\Emotional_Watercolor_Moss.safetensors`（权重 0.42）→ 营造雨夜霓虹与钟表铺台灯的温润绘本水彩氛围\n"
        "- 预期画面效果：类似新海诚/剧场版动画绘本的通透手绘水彩，人物五官精致，背景自动开启 BiRefNet 柔和虚化留白，搭配「寒蝉半圆体 + 霞鹜文楷 + 得意黑」免费商用字体。\n\n"
        "■ 风格备选（如想换口味）：\n"
        "- 方案 B（现代全彩条漫 `modern_webtoon_strip`）：去掉水彩 LoRA，仅用 Anime LoRA 0.42 + 左到右横排气泡，线条更明快，适合手机竖屏滑读。\n"
        "- 方案 C（经典黑白漫 `shonen_bw_screentone`）：改用 Anima 引擎纯黑白 G 笔墨线 + 65LPI 网点，推理速度翻倍、纯正纸漫质感。\n\n"
        "- 质量与确认节奏：默认开启 Style Lock v2 + 自动质量门禁自愈；后续将在 [人设圣经 / 定妆图 / 分镜脚本"
        + gate6_line
        + "] 暂停请你拍板。\n"
        "👉 请直接回复「按 A 开工」，或告诉我调整意向（例如「换 B，但保留右翻竖排」/「按 A，水彩权重降到 0.3」/「按 A，后续无需确认全自动跑完」）。\n"
        "```\n\n"
        "**示例 B（原作漫画重绘 — 草稿网漫/黑白漫场景）**：\n\n"
        "```markdown\n"
        "【原漫重绘方案推荐与确认（Gate 1 + Gate 2）】\n"
        "我已扫描你的原漫 PDF（共 18 页，源图为简笔草稿网漫风格），推荐以下重绘配置：\n"
        "■ 推荐首选（方案 A）：`webcomic_to_anime_color`（潦草网漫 → 全彩精绘），切片第 1–4 页试做；\n"
        "  基模 MOSS Edit + `MOSS-Image-Anime-LoRA-ComfyUI`（权重 0.18，低权重留住原作构图灵魂同时升维村田级精绘）+ 自动清理手绘片假名拟声词与角标。\n"
        "■ 备选（方案 B）：`bw_to_full_color`（若原作本身已是精细出版黑白线稿，改为高忠实度官方上色，Anime LoRA 0.36，100% 锁原线稿）。\n"
        "👉 请回复「按 A 重绘第 1–4 页」（或指定页码区间 / 切换 B / 声明「无需确认全自动跑完」）。\n"
        "```\n\n"
        "### 闸口 3（小说必问 / 重绘可选）：角色人设与场景圣经文字定稿（`gate_3_bible`）\n\n"
        "调用 `step_bible_extract` + `characters_drift_lint` 后暂停，给出清晰定稿建议与示例：\n\n"
        "```markdown\n"
        "【角色与场景圣经确认（Gate 3）】\n"
        "- 角色清单（已按防漂移规范精简锚点）：\n"
        "  1. 林川（男，22岁修表学徒）：微乱黑短发、棕色眼眸、微旧暖褐帆布夹克、内搭米白衬衫、背黄铜齿轮工具包\n"
        "  2. 少女机器人·铃（女，外表17岁）：齐肩银灰直发、淡蓝清澈眼眸、米白百褶连衣裙、耳侧圆形复古黄铜接口\n"
        "- 核心场景与主光影：\n"
        "  1. 城际雨夜高架电车（夜 / 暖橘与靛蓝霓虹穿过湿润车窗）\n"
        "  2. 海风街林氏钟表铺（夜 / 暖黄台灯与木质工作台黄铜齿轮）\n"
        "- 防微漂移体检（characters_drift_lint）：已自动建议简化 1 处易抖动细碎饰品（胸前微型发条改在中近景强调）。\n"
        "👉 确认无误请回复「确认人设，开始生成定妆图」（或直接微调，如「把林川夹克改成深藏青色，铃改为长马尾」）。\n"
        "```\n\n"
        "### 闸口 4（小说必问 / 重绘可选）：角色与场景定妆参考图验收（`gate_4_references`）\n\n"
        "调用 `step_ref_generate` 后附上预览图（`panel_snapshot` / 路径）并给出验收焦点：\n\n"
        "```markdown\n"
        "【定妆参考图验收（Gate 4）】\n"
        "- 已生成角色三视图 2 张（林川、铃）+ 核心场景设定图 2 张（雨夜电车、钟表铺）。\n"
        "- 建议重点核对：1) 林川少年感与暖褐夹克版型是否符合想象；2) 铃的淡蓝眼眸与耳侧黄铜接口是否清晰；3) 角色与场景水彩笔触是否一致（无 3D 割裂）。\n"
        "👉 确认无误请回复「定妆图通过，进入分镜编排」（或指定单张微调，例如「铃的脸再幼态柔和一点，重绘铃的定妆图」）。\n"
        "```\n\n"
        "### 闸口 5（小说推荐 / 重绘跳过）：分镜节奏与对白剧本快审（`gate_5_storyboard`）\n\n"
        "调用 `step_storyboard_plan`（零生图耗时）后输出每页节奏简表：\n\n"
        "```markdown\n"
        "【分镜与对白快审（Gate 5）】\n"
        "- Page 1（4 格 · 建立雨夜相遇）：P1_1 雨夜电车大远景空镜 → P1_2 林川打盹中景 → P1_3 金属轻响抬头 → P1_4 少女前倾眼眸微光特写（对白：「下一站……是海风钟表街吗？」）\n"
        "- Page 2（4 格 · 昏迷与车票伏笔）：P2_1 灯光闪烁断电 → P2_2 林川跨步接住（破框张力）→ P2_3 泛黄旧车票特写 → P2_4 林川认出祖父笔迹震撼眼神\n"
        "- 校验结果：已核对所有对白归属与旁白分离，每页均含呼吸空镜与翻页悬念。\n"
        "👉 确认无误请回复「分镜通过，开始绘制」（或微调，如「第 1 页第 4 格改成半身中景，再加一句内心独白」）。\n"
        "```\n\n"
        "### 闸口 6（长篇 >= 6 页推荐）：第 1 页试片与主画风锚点确认（`gate_6_page1_anchor`）\n\n"
        "第 1 页渲染完成并自动锁定 512px Master Style Anchor 后展示 `page_snapshot`：\n\n"
        "```markdown\n"
        "【第 1 页试片与主画风锚点确认（Gate 6）】\n"
        "- 第 1 页成品预览如上（VQA 预检 96 分，0 P0 缺陷），系统已自动锁定 `p1_1` 为全书 512px 主画风锚点（Style Lock v2）。\n"
        "- 建议验收：水彩笔触浓淡是否满意？两位主角五官气质是否稳定？竖排气泡位置与字号是否舒适？\n"
        "- 如觉得水彩偏浓/偏淡，现在调整权重仅需重绘第 1 页；确认后将全自动绘制第 2–8 页并执行自动质量门禁自愈。\n"
        "👉 请回复「试片通过，继续绘制第 2–8 页」（或「把水彩权重降到 0.30 重试第 1 页」）。\n"
        "```\n\n"
        "---\n\n"
        "## 交付与显存收尾规范\n"
        "- 全部页面完成后执行 `style_coherence_audit` / `project_visual_qa` 复核（目标 VQA >= 90、画风锁 >= 90、0 P0 缺陷），按需导出 PDF / 条漫 / CBZ / 宣发海报 / 2.5D 动态漫画。\n"
        "- 若使用了本地 ComfyUI，交付前主动调用 `vram_release` 释放 GPU 显存。\n"
    )


def build_workflow_guide(
    *,
    mode: str = "all",
    pages: int = 4,
    installed_loras: list[str] | None = None,
) -> dict[str, Any]:
    """Build the canonical Workflow Guide, Genre Recommendations Matrix & Agent Interactive Template payload."""
    mode_raw = str(mode or "all").strip().lower()
    if mode_raw not in ("all", "novel2manga", "manga2manga"):
        mode_raw = "all"
    p_cnt = max(1, min(100, int(pages or 4)))

    all_workflows = {
        "novel2manga": {
            "mode": "novel2manga",
            "label": "小说 / 故事转漫画",
            "default_pause_gates": default_pause_gates_for("novel2manga", pages=p_cnt),
            "stages": copy.deepcopy(_WORKFLOW_STAGES["novel2manga"]),
            "gates": _gates_for_mode("novel2manga", pages=p_cnt),
        },
        "manga2manga": {
            "mode": "manga2manga",
            "label": "原作漫画商业重绘",
            "default_pause_gates": default_pause_gates_for("manga2manga", pages=p_cnt),
            "stages": copy.deepcopy(_WORKFLOW_STAGES["manga2manga"]),
            "gates": _gates_for_mode("manga2manga", pages=p_cnt),
        },
    }
    workflows = all_workflows if mode_raw == "all" else {mode_raw: all_workflows[mode_raw]}
    detected_loras = list(installed_loras) if installed_loras is not None else _detect_local_loras()
    genre_recs = build_genre_recommendations(mode=mode_raw, installed_loras=detected_loras)

    return {
        "ok": True,
        "version": PROTOCOL_VERSION,
        "default_policy": DEFAULT_POLICY,
        "bypass_phrases": list(BYPASS_PHRASES),
        "consultative_rules": list(CONSULTATIVE_RULES),
        "genre_recommendations": genre_recs,
        "detected_local_loras_count": len(detected_loras),
        "pages": p_cnt,
        "mode": mode_raw,
        "workflows": workflows,
        "agent_prompt_template_md": render_agent_prompt_template_md(mode=mode_raw, pages=p_cnt),
    }


def _sanitize_gate_list(raw: Any, *, pausable_only: bool = False) -> list[str]:
    if not isinstance(raw, (list, tuple, set)):
        return []
    allowed = set(PAUSABLE_GATE_IDS) if pausable_only else set(ALL_GATE_IDS)
    seen: set[str] = set()
    out: list[str] = []
    for item in raw:
        gid = str(item or "").strip()
        if gid in allowed and gid not in seen:
            seen.add(gid)
            out.append(gid)
    order_map = {g["id"]: g["order"] for g in CANONICAL_GATES}
    out.sort(key=lambda gid: order_map.get(gid, 999))
    return out


def normalize_workflow_gates_config(
    raw: dict[str, Any] | None,
    *,
    mode: str = "novel2manga",
    pages: int = 4,
    default_auto_approve: bool = True,
) -> dict[str, Any]:
    """Normalize a raw `workflow_gates` config dict into the canonical persisted structure."""
    norm_mode = normalize_workflow_mode(mode)
    cfg = raw if isinstance(raw, dict) else {}

    has_explicit_auto = "auto_approve" in cfg and cfg["auto_approve"] is not None
    has_explicit_pause = "pause_at_gates" in cfg and isinstance(cfg["pause_at_gates"], list)

    if has_explicit_auto:
        auto_approve = bool(cfg["auto_approve"])
    elif has_explicit_pause and len(cfg["pause_at_gates"]) > 0:
        auto_approve = False
    else:
        auto_approve = bool(default_auto_approve)

    if has_explicit_pause:
        pause_at_gates = _sanitize_gate_list(cfg["pause_at_gates"], pausable_only=True)
    elif not auto_approve:
        pause_at_gates = default_pause_gates_for(norm_mode, pages=pages)
    else:
        pause_at_gates = []

    confirmed_gates = _sanitize_gate_list(cfg.get("confirmed_gates") or [], pausable_only=False)
    awaiting_raw = str(cfg.get("awaiting_gate") or "").strip() or None
    if awaiting_raw not in ALL_GATE_IDS or auto_approve or (awaiting_raw in confirmed_gates):
        awaiting_raw = None

    notes = dict(cfg.get("notes") or {}) if isinstance(cfg.get("notes"), dict) else {}
    pending_gates = [] if auto_approve else [g for g in pause_at_gates if g not in confirmed_gates]
    next_gate = awaiting_raw or (pending_gates[0] if pending_gates else None)

    return {
        "mode": norm_mode,
        "auto_approve": auto_approve,
        "pause_at_gates": pause_at_gates,
        "confirmed_gates": confirmed_gates,
        "pending_gates": pending_gates,
        "next_gate": next_gate,
        "awaiting_gate": awaiting_raw,
        "notes": notes,
        "updated_at": str(cfg.get("updated_at") or time.strftime("%Y-%m-%dT%H:%M:%S")),
    }


def _enrich_project_gate_response(project_id: str, state: dict[str, Any], *, pages: int = 4) -> dict[str, Any]:
    awaiting = state.get("awaiting_gate")
    awaiting_info = copy.deepcopy(CANONICAL_GATE_MAP[awaiting]) if awaiting in CANONICAL_GATE_MAP else None
    next_g = state.get("next_gate")
    next_info = copy.deepcopy(CANONICAL_GATE_MAP[next_g]) if next_g in CANONICAL_GATE_MAP else None
    return {
        "ok": True,
        "project_id": project_id,
        "mode": state["mode"],
        "auto_approve": bool(state["auto_approve"]),
        "pause_at_gates": list(state["pause_at_gates"]),
        "confirmed_gates": list(state["confirmed_gates"]),
        "pending_gates": list(state["pending_gates"]),
        "next_gate": next_g,
        "next_gate_info": next_info,
        "awaiting_gate": awaiting,
        "awaiting_gate_info": awaiting_info,
        "notes": dict(state.get("notes") or {}),
        "updated_at": state.get("updated_at") or time.strftime("%Y-%m-%dT%H:%M:%S"),
        "gates_catalog": _gates_for_mode(state["mode"], pages=pages),
    }


def load_project_workflow_gates(projects_dir: Path, project_id: str) -> dict[str, Any]:
    """Load persisted HIL confirmation gate state for a project."""
    pdir = _resolve_project_dir(projects_dir, project_id)
    wb_meta = load_workbench_meta(pdir)
    manifest = _read_json(pdir / "manifest.json") or {}
    mode = normalize_workflow_mode(
        (wb_meta.get("workflow_gates") or {}).get("mode")
        if isinstance(wb_meta.get("workflow_gates"), dict)
        else manifest.get("mode")
    )
    pages_cnt = len(manifest.get("pages") or []) or 4
    raw_gates = wb_meta.get("workflow_gates") if isinstance(wb_meta.get("workflow_gates"), dict) else None
    state = normalize_workflow_gates_config(
        raw_gates,
        mode=mode,
        pages=pages_cnt,
        default_auto_approve=(raw_gates is None),
    )
    return _enrich_project_gate_response(pdir.name, state, pages=pages_cnt)


def update_project_workflow_gates(
    projects_dir: Path,
    project_id: str,
    patch: dict[str, Any],
) -> dict[str, Any]:
    """Update & persist per-project HIL confirmation gate config/confirmations in `workbench_meta.json`."""
    pdir = _resolve_project_dir(projects_dir, project_id)
    wb_meta = load_workbench_meta(pdir)
    manifest = _read_json(pdir / "manifest.json") or {}
    pages_cnt = int(patch.get("pages") or len(manifest.get("pages") or []) or 4)
    cur_raw = wb_meta.get("workflow_gates") if isinstance(wb_meta.get("workflow_gates"), dict) else {}
    mode = normalize_workflow_mode(patch.get("mode") or cur_raw.get("mode") or manifest.get("mode"))

    has_confirm_intent = bool(patch.get("confirm_gate")) or bool(patch.get("confirm_gates")) or bool(patch.get("awaiting_gate"))
    cur = normalize_workflow_gates_config(
        cur_raw,
        mode=mode,
        pages=pages_cnt,
        default_auto_approve=(not bool(cur_raw) and not has_confirm_intent),
    )

    if patch.get("mode"):
        cur["mode"] = normalize_workflow_mode(patch["mode"])

    if "pause_at_gates" in patch and patch["pause_at_gates"] is not None:
        cur["pause_at_gates"] = _sanitize_gate_list(patch["pause_at_gates"], pausable_only=True)
        if "auto_approve" not in patch or patch["auto_approve"] is None:
            cur["auto_approve"] = len(cur["pause_at_gates"]) == 0

    if "auto_approve" in patch and patch["auto_approve"] is not None:
        cur["auto_approve"] = bool(patch["auto_approve"])
        if not cur["auto_approve"] and not cur["pause_at_gates"] and "pause_at_gates" not in patch:
            cur["pause_at_gates"] = default_pause_gates_for(cur["mode"], pages=pages_cnt)

    to_confirm: list[str] = []
    if patch.get("confirm_gate"):
        to_confirm.append(str(patch["confirm_gate"]).strip())
    if isinstance(patch.get("confirm_gates"), list):
        to_confirm.extend(str(x).strip() for x in patch["confirm_gates"] if str(x).strip())

    note_txt = str(patch.get("note") or "").strip()
    notes = dict(cur.get("notes") or {})
    confirmed = list(cur.get("confirmed_gates") or [])
    for gid in to_confirm:
        if gid not in ALL_GATE_IDS:
            raise ValueError(f"Unknown workflow gate '{gid}'. Valid gates: {', '.join(ALL_GATE_IDS)}")
        if gid not in confirmed:
            confirmed.append(gid)
        if note_txt:
            notes[gid] = note_txt
    cur["confirmed_gates"] = _sanitize_gate_list(confirmed, pausable_only=False)
    cur["notes"] = notes

    if "awaiting_gate" in patch:
        aw = str(patch.get("awaiting_gate") or "").strip() or None
        if aw is not None and aw not in ALL_GATE_IDS:
            raise ValueError(f"Unknown awaiting_gate '{aw}'")
        cur["awaiting_gate"] = aw
    elif cur.get("awaiting_gate") in cur["confirmed_gates"] or cur["auto_approve"]:
        cur["awaiting_gate"] = None

    cur["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    final_state = normalize_workflow_gates_config(
        cur,
        mode=cur["mode"],
        pages=pages_cnt,
        default_auto_approve=cur["auto_approve"],
    )
    wb_meta["workflow_gates"] = final_state
    _write_json(pdir / "workbench_meta.json", wb_meta)
    return _enrich_project_gate_response(pdir.name, final_state, pages=pages_cnt)


def should_pause_at_gate(work_dir: Path, gate_id: str) -> tuple[bool, dict[str, Any]]:
    """Return `(should_pause, state)` by reading persisted `workbench_meta.json['workflow_gates']`."""
    wb_meta = load_workbench_meta(work_dir)
    raw = wb_meta.get("workflow_gates")
    if not isinstance(raw, dict):
        return False, normalize_workflow_gates_config(None, default_auto_approve=True)
    manifest = _read_json(work_dir / "manifest.json") or {}
    pages_cnt = len(manifest.get("pages") or []) or 4
    state = normalize_workflow_gates_config(
        raw,
        mode=str(raw.get("mode") or manifest.get("mode") or "novel2manga"),
        pages=pages_cnt,
        default_auto_approve=True,
    )
    if state["auto_approve"]:
        return False, state
    should = gate_id in state["pause_at_gates"] and gate_id not in state["confirmed_gates"]
    return should, state


# ============================================================================
# R8: Zero-Copy Runtime HIL Gate Enforcement & Planning Nudges
# ============================================================================

TOOL_PREREQUISITE_GATES: dict[str, dict[str, list[str]]] = {
    "novel_to_manga": {
        "novel2manga": ["gate_1_scope", "gate_2_style_model_lora"],
        "manga2manga": ["gate_1_scope", "gate_2_style_model_lora"],
    },
    "comic_to_manga": {
        "novel2manga": ["gate_1_scope", "gate_2_style_model_lora"],
        "manga2manga": ["gate_1_scope", "gate_2_style_model_lora"],
    },
    "step_ref_generate": {
        "novel2manga": ["gate_2_style_model_lora", "gate_3_bible"],
        "manga2manga": ["gate_2_style_model_lora"],
    },
    "step_panels_render": {
        "novel2manga": ["gate_4_references"],
        "manga2manga": ["gate_2_style_model_lora"],
    },
    "project_continue_pages": {
        "novel2manga": ["gate_4_references"],
        "manga2manga": ["gate_2_style_model_lora"],
    },
}


def _pick_primary_and_alt_recommendations(
    recs: list[dict[str, Any]],
    *,
    mode: str,
    style: str = "",
    redraw_mode: str = "",
    hint_text: str = "",
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    if not recs:
        return None, []
    style_low = style.strip().lower()
    redraw_low = redraw_mode.strip().lower()
    hint_low = hint_text.strip().lower()

    def _score(item: dict[str, Any]) -> int:
        s = 0
        if redraw_low and str(item.get("redraw_mode") or "").lower() == redraw_low:
            s += 100
        if style_low and (
            str(item.get("recommended_preset") or "").lower() == style_low
            or str(item.get("style_preset") or "").lower() == style_low
        ):
            s += 80
        gid = str(item.get("genre_id") or "")
        if any(k in hint_low for k in ("水彩", "治愈", "温情", "恋爱", "电车", "发条", "watercolor", "healing")) and gid == "healing_scifi_watercolor":
            s += 50
        if any(k in hint_low for k in ("条漫", "甜宠", "校园", "都市", "webtoon")) and gid == "urban_romance_webtoon":
            s += 50
        if any(k in hint_low for k in ("武侠", "仙侠", "古风", "修仙", "水墨", "江湖", "guofeng")) and gid == "wuxia_xianxia_fantasy":
            s += 50
        if any(k in hint_low for k in ("热血", "格斗", "少年", "战斗", "shonen")) and gid == "shonen_action_bw":
            s += 50
        if any(k in hint_low for k in ("赛博", "悬疑", "暗黑", "侦探", "推理", "seinen", "cyber")) and gid == "cyberpunk_mystery_seinen":
            s += 50
        if mode == "manga2manga" and any(k in hint_low for k in ("上色", "黑白漫", "colorize")) and gid == "redraw_bw_to_color":
            s += 40
        return s

    ranked = sorted(recs, key=_score, reverse=True)
    primary = ranked[0]
    alts = [r for r in ranked[1:3]]
    return primary, alts


def _format_lora_lines(loras: list[dict[str, Any]]) -> list[str]:
    if not loras:
        return ["  - 无需额外风格 LoRA（原生基模直接输出纯正墨线/质感，速度更快）"]
    lines: list[str] = []
    for idx, lora in enumerate(loras, start=1):
        name = str(lora.get("name") or "")
        weight = lora.get("weight", 0.4)
        reason = str(lora.get("reason") or lora.get("purpose") or "")
        inst = lora.get("installed")
        badge = "（本机已装）" if inst is True else ("（未检测到本地文件，可用 lora_download 获取或暂跳过）" if inst is False else "")
        lines.append(f"  {idx}) `{name}`（权重 {weight}）{badge} → {reason}")
    return lines


def _build_consultative_confirmation_message(
    *,
    tool_name: str,
    mode: str,
    args: dict[str, Any],
    blocking_gates: list[str],
    recs: list[dict[str, Any]],
    manifest: dict[str, Any] | None = None,
) -> str:
    title = str(args.get("title") or (manifest or {}).get("title") or args.get("project_id") or "新漫画项目").strip()
    pages = int(args.get("pages") or len((manifest or {}).get("pages") or []) or (4 if mode == "novel2manga" else 4))
    style_hint = str(args.get("style") or ((manifest or {}).get("style") or {}).get("preset") or "")
    redraw_hint = str(args.get("redraw_mode") or "")
    text_hint = f"{title} {str(args.get('story') or '')[:300]} {style_hint} {redraw_hint}"
    primary, alts = _pick_primary_and_alt_recommendations(
        recs, mode=mode, style=style_hint, redraw_mode=redraw_hint, hint_text=text_hint
    )

    if tool_name in ("novel_to_manga", "comic_to_manga"):
        mode_label = "小说转漫画" if mode == "novel2manga" else "原作漫画商业重绘"
        lines: list[str] = [
            f"【开拍前方案推荐与确认（Gate 1 + Gate 2 · {mode_label}）】",
            f"准备启动《{title}》（计划 {pages} 页）。开工烧卡前，先为你拟好最契合题材的推荐配置，请确认或微调：",
            "",
        ]
        if primary:
            lines.append(f"■ 主推方案 A（{primary['label']} · 预设 `{primary['recommended_preset']}`）：")
            lines.append(f"- 推荐理由：{primary.get('why_recommended') or primary['expected_visual_effect']}")
            lines.append(f"- 基模架构与模型：`{primary['architecture']}` / `{primary['model']}`")
            lines.append("- 推荐 LoRA 组合与作用：")
            lines.extend(_format_lora_lines(primary.get("loras") or []))
            lines.append(f"- 预期画面效果：{primary['expected_visual_effect']}")
        alt_entry = primary.get("alternative_choice") if isinstance(primary, dict) else None
        if isinstance(alt_entry, dict) and (alt_entry.get("summary") or alt_entry.get("label")):
            lines.append("")
            lines.append(f"■ 风格备选 B：{alt_entry.get('summary') or alt_entry.get('label')}")
        elif alts:
            b = alts[0]
            lines.append("")
            lines.append(f"■ 风格备选 B（{b['label']} · `{b['recommended_preset']}` / `{b['architecture']}`）：{b['expected_visual_effect']}")
        if len(alts) >= 2:
            c = alts[1]
            lines.append(f"■ 风格备选 C（{c['label']} · `{c['recommended_preset']}` / `{c['architecture']}`）：{c['expected_visual_effect']}")
        pause_note = (
            "人设圣经 / 定妆图 / 分镜脚本 / 第1页试片与主画风锚点"
            if pages >= 6
            else ("人设圣经 / 定妆图 / 分镜脚本" if mode == "novel2manga" else "第1页试片确认（可选）")
        )
        lines.extend(
            [
                "",
                f"- 确认节奏：默认开启 Style Lock v2 + 自动质量门禁自愈，后续将在 [{pause_note}] 暂停请你拍板。",
                "👉 请直接回复「按 A 开工」，或告诉我调整意向（如「换 B，把水彩权重降到 0.3」/「无需确认，直接全自动跑完」）。",
            ]
        )
        return "\n".join(lines)

    if tool_name == "step_ref_generate":
        chars = list((manifest or {}).get("characters") or [])
        locs = list((manifest or {}).get("locations") or [])
        lines = [
            f"【生成定妆参考图前确认（{' + '.join(blocking_gates)}）】",
            f"即将为项目《{title}》消耗 GPU 生成角色/场景定妆参考图。动工前请先确认以下人设与画风方案：",
            "",
        ]
        if chars:
            lines.append("■ 已提炼角色圣经：")
            for idx, ch in enumerate(chars[:6], start=1):
                if isinstance(ch, dict):
                    slots = ch.get("slots") if isinstance(ch.get("slots"), dict) else {}
                    desc = " / ".join(str(v) for v in (slots.get("head"), slots.get("outfit"), slots.get("accessories")) if v)
                    lines.append(f"  {idx}. {ch.get('name') or ch.get('id')}（{ch.get('gender_tag') or ''}）：{desc or ch.get('role_summary') or '待补充外观描述'}")
        if locs:
            loc_names = "、".join(str(l.get("name") or l.get("id")) for l in locs[:5] if isinstance(l, dict))
            lines.append(f"■ 核心场景：{loc_names}")
        if primary:
            lines.extend(
                [
                    "",
                    f"■ 推荐定妆画风方案 A（{primary['label']} · `{primary['recommended_preset']}`）：",
                    f"- 基模：`{primary['architecture']}` / `{primary['model']}`",
                    "- LoRA 与作用：",
                    *_format_lora_lines(primary.get("loras") or []),
                    f"- 预期效果：{primary['expected_visual_effect']}",
                ]
            )
            alt_entry = primary.get("alternative_choice")
            if isinstance(alt_entry, dict) and alt_entry.get("summary"):
                lines.append(f"■ 风格备选 B：{alt_entry['summary']}")
        lines.append("")
        lines.append("👉 确认无误请回复「确认人设与画风，开始生成定妆图」（或直接修改角色特征 / 切换备选 B / 回复「后续无需确认全自动跑完」）。")
        return "\n".join(lines)

    # step_panels_render / project_continue_pages
    lines = [
        f"【批量绘制正文页面前确认（{' + '.join(blocking_gates)}）】",
        f"即将为项目《{title}》批量渲染正文漫画页（目标 {pages} 页）。进入烧卡渲染前，请先确认定妆参考图与画风方案是否满意：",
        "",
    ]
    if "gate_4_references" in blocking_gates:
        lines.append("- 重点验收：角色三视图五官/发色/服装与场景定妆图是否符合预期、画风介质是否统一（此时改脸成本最低）。")
    if primary:
        lines.append(f"- 当前主推画风方案 A（`{primary['recommended_preset']}` / `{primary['architecture']}`）：{primary['expected_visual_effect']}")
        alt_entry = primary.get("alternative_choice")
        if isinstance(alt_entry, dict) and alt_entry.get("summary"):
            lines.append(f"- 如需调整风格（备选 B）：{alt_entry['summary']}")
    lines.append("")
    lines.append("👉 确认无误请回复「确认，开始批量绘制正文页面」（或指定某角色定妆图重绘 / 回复「后续无需确认全自动跑完」）。")
    return "\n".join(lines)


def check_tool_hil_gate(
    tool_name: str,
    args: dict[str, Any] | None = None,
    *,
    projects_dir: Path | None = None,
    installed_loras: list[str] | None = None,
) -> dict[str, Any] | None:
    """Check whether an expensive MCP Agent tool call has satisfied prerequisite HIL confirmation gates.

    Returns ``None`` when allowed to proceed, or a structured ``status="confirmation_required"``
    payload with live ``genre_recommendations`` and a ready-to-send Chinese ``suggested_message_to_user``.
    """
    if tool_name not in TOOL_PREREQUISITE_GATES:
        return None
    call_args = args if isinstance(args, dict) else {}

    # 1. Explicit opt-out or explicit confirmation flag on this call
    if call_args.get("auto_approve") is True or call_args.get("user_confirmed") is True:
        return None
    raw_arg_wg = call_args.get("workflow_gates")
    if isinstance(raw_arg_wg, dict) and raw_arg_wg.get("auto_approve") is True:
        return None

    # 2. Inspect persisted project state when project_id is provided
    project_id = str(call_args.get("project_id") or "").strip()
    manifest: dict[str, Any] | None = None
    confirmed_gates: set[str] = set()
    if project_id and projects_dir is not None:
        try:
            pdir = _resolve_project_dir(projects_dir, project_id)
            raw_m = _read_json(pdir / "manifest.json")
            if isinstance(raw_m, dict):
                manifest = raw_m
            wb_meta = load_workbench_meta(pdir)
            raw_wg = wb_meta.get("workflow_gates")
            if isinstance(raw_wg, dict):
                if raw_wg.get("auto_approve") is True:
                    return None
                confirmed_gates = {str(g).strip() for g in (raw_wg.get("confirmed_gates") or []) if str(g).strip()}
        except Exception:
            pass

    if tool_name == "novel_to_manga":
        mode = "novel2manga"
    elif tool_name == "comic_to_manga":
        mode = "manga2manga"
    else:
        mode = normalize_workflow_mode(call_args.get("mode") or (manifest or {}).get("mode") or "novel2manga")

    required_gates = list(TOOL_PREREQUISITE_GATES[tool_name].get(mode) or [])
    blocking_gates = [g for g in required_gates if g not in confirmed_gates]
    if not blocking_gates:
        return None

    detected_loras = list(installed_loras) if installed_loras is not None else _detect_local_loras()
    recs = build_genre_recommendations(mode=mode, installed_loras=detected_loras)
    suggested_msg = _build_consultative_confirmation_message(
        tool_name=tool_name,
        mode=mode,
        args=call_args,
        blocking_gates=blocking_gates,
        recs=recs,
        manifest=manifest,
    )
    blocking_details = [
        {
            "id": gid,
            "title": CANONICAL_GATE_MAP[gid]["title"],
            "summary": CANONICAL_GATE_MAP[gid]["summary"],
            "confirm_items": list(CANONICAL_GATE_MAP[gid]["confirm_items"]),
        }
        for gid in blocking_gates
        if gid in CANONICAL_GATE_MAP
    ]
    how_to_proceed: dict[str, Any] = {
        "step_1_ask_user": "将上方 `suggested_message_to_user`（含主推方案 A + 备选方案 B + 模型/LoRA 作用与预期画面效果）展示给用户确认，严禁扔空白问卷。",
        "step_2_after_user_confirms": (
            f"用户确认后，调用 `workflow_gate_confirm(project_id='{project_id}', confirm_gates={blocking_gates})` "
            f"再调用 `{tool_name}`；或直接在 `{tool_name}` 传入 `user_confirmed=true`。"
            if project_id
            else f"用户确认方案后，重新调用 `{tool_name}` 并传入 `user_confirmed=true`（如需在后续阶段暂停确认，同时传入 `workflow_gates={{'auto_approve': false, 'pause_at_gates': [...]}}`）。"
        ),
        "step_3_if_user_explicitly_opts_out": (
            f"仅当用户明确说出『无需确认 / 不用确认 / 全自动 / 一键直出』时，传入 `auto_approve=true` 再次调用 `{tool_name}`"
            + (f"（或先调用 `workflow_gate_confirm(project_id='{project_id}', auto_approve=true)`）。" if project_id else "。")
        ),
        "recommended_confirm_call": (
            {
                "tool": "workflow_gate_confirm",
                "arguments": {"project_id": project_id, "confirm_gates": blocking_gates},
            }
            if project_id
            else {
                "tool": tool_name,
                "arguments_patch": {"user_confirmed": True},
            }
        ),
    }

    return {
        "ok": False,
        "status": "confirmation_required",
        "tool": tool_name,
        "mode": mode,
        "project_id": project_id or None,
        "default_policy": DEFAULT_POLICY,
        "blocking_gates": blocking_gates,
        "blocking_gate_details": blocking_details,
        "bypass_phrases": list(BYPASS_PHRASES),
        "detected_local_loras_count": len(detected_loras),
        "genre_recommendations": recs,
        "suggested_message_to_user": suggested_msg,
        "how_to_proceed": how_to_proceed,
    }


def build_next_hil_gate_hint(
    tool_name: str,
    result: dict[str, Any] | None,
    *,
    projects_dir: Path | None = None,
) -> dict[str, Any] | None:
    """Return a compact `next_hil_gate` guidance dict for non-blocking planning tools (unless project opted into auto_approve)."""
    res = result if isinstance(result, dict) else {}
    project_id = str(res.get("project_id") or "").strip()
    mode = normalize_workflow_mode(res.get("mode") or "novel2manga")
    confirmed_gates: set[str] = set()

    if project_id and projects_dir is not None:
        try:
            pdir = _resolve_project_dir(projects_dir, project_id)
            wb_meta = load_workbench_meta(pdir)
            raw_wg = wb_meta.get("workflow_gates")
            if isinstance(raw_wg, dict):
                if raw_wg.get("auto_approve") is True:
                    return None
                confirmed_gates = {str(g).strip() for g in (raw_wg.get("confirmed_gates") or []) if str(g).strip()}
                if raw_wg.get("mode"):
                    mode = normalize_workflow_mode(raw_wg.get("mode"))
            raw_m = _read_json(pdir / "manifest.json")
            if isinstance(raw_m, dict) and raw_m.get("mode"):
                mode = normalize_workflow_mode(raw_m.get("mode"))
        except Exception:
            pass

    target_gate: str | None = None
    guidance = ""
    if tool_name == "project_create":
        if "gate_2_style_model_lora" not in confirmed_gates:
            target_gate = "gate_2_style_model_lora"
            guidance = "项目已建档（0 显存）。除非用户明确说过「无需确认」，请先向用户展示推荐画风/基模/LoRA 方案 A + 备选 B 并确认后再消耗 GPU 生成参考图或正文。"
        elif mode == "novel2manga" and "gate_3_bible" not in confirmed_gates:
            target_gate = "gate_3_bible"
            guidance = "下一步请调用 `step_bible_extract` + `characters_drift_lint` 提炼角色与场景圣经，并请用户确认后再生成定妆图。"
    elif tool_name == "step_bible_extract":
        if "gate_3_bible" not in confirmed_gates:
            target_gate = "gate_3_bible"
            guidance = "人设与场景圣经已提炼。请先运行 `characters_drift_lint` 并向用户展示角色名单、外观锚点与场景列表，获得确认并调用 `workflow_gate_confirm` 后再执行 `step_ref_generate`。"
    elif tool_name == "step_ref_generate":
        if "gate_4_references" not in confirmed_gates:
            target_gate = "gate_4_references"
            guidance = "角色/场景定妆参考图已生成。请先向用户展示定妆图预览验收（改脸/换衣此时成本最低），确认并调用 `workflow_gate_confirm` 后再进入批量正文绘制。"
    elif tool_name == "step_storyboard_plan":
        if mode != "manga2manga" and "gate_5_storyboard" not in confirmed_gates:
            target_gate = "gate_5_storyboard"
            guidance = "多页分镜与对白脚本已规划（0 生图耗时）。建议先向用户快审每页格数节奏与对白归属，确认后再开始逐页烧卡绘制。"

    if not target_gate or target_gate not in CANONICAL_GATE_MAP:
        return None

    gate_meta = CANONICAL_GATE_MAP[target_gate]
    return {
        "gate_id": target_gate,
        "gate_title": gate_meta["title"],
        "stage": gate_meta["stage"],
        "action_required": "confirm_with_user_unless_opted_out",
        "guidance": guidance,
        "confirm_tool": "workflow_gate_confirm",
        "confirm_args": {"project_id": project_id, "confirm_gate": target_gate} if project_id else {"confirm_gate": target_gate},
        "bypass_hint": "仅当用户明确表达「无需确认 / 全自动 / 一键直出」时，可调用 workflow_gate_confirm(auto_approve=true) 跳过后续确认。",
    }
