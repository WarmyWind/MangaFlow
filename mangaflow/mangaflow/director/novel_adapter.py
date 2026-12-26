"""Novel-to-Manga Director Engine.

Transforms any novel chapter, outline, or script into a production-ready ProjectManifest:
1. Story beat structuring & page pacing plan (incorporating manga-editor-desu's page-guideline methodology).
2. Character & Location Visual Bible extraction (frame-scoped head/upper/lower slots + unique signature anchors).
3. Non-repeating Polygon Page Template allocation + per-panel directorial scripting with rhythm QA validation.
4. Full prompt compilation & reference-sheet wiring for both Nano Banana and ComfyUI backends.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any

logger = logging.getLogger("mangaflow.director")

from ..core.models import (
    BubbleKind,
    CharacterBible,
    CharacterLayeredSlots,
    LocationBible,
    PageSpec,
    PanelRole,
    PanelSpec,
    ProjectManifest,
    StyleSpec,
    TextOrientation,
    TextOverlay,
)
from ..core.styles import GENRE_DIRECTOR_GUIDANCE
from ..postprocess.compositor import _contains_cjk, normalize_cjk_punctuation
from ..providers.base import LLMProvider
from ..providers.llm import extract_json_object
from .prompt_compiler import compile_panel_prompts
from .templates import choose_template, materialize_template


BIBLE_SYSTEM_PROMPT = """你是顶级日本商业漫画杂志的资深总编与美术总监。
请从用户提供的小说/剧本中，提炼全话的**角色视觉圣经（characters）**与**核心场景圣经（locations）**。

【核心规则】
1. **剪影区分度与常驻配角建档**：主要角色尽量聚焦在 2–4 人，但**凡在 >=2 格中露正脸并开口说话的重要配角（如老鉴定师、店长、同事等），也必须建立独立 `CharacterBible` 档案**（锁定其发型、胡须与衣着，严禁跨格从满头白发变秃顶！）；每人必须拥有 1 个极高辨识度的“唯一视觉锚点”（如：头顶呆毛、双侧五瓣花坠发饰、左眼疤痕、圆框眼镜）。
2. **景别分层词槽与双世界严格隔离（关键！）**：每个角色的英文描述必须严格拆分为：
   - `head`: 脸型、眼型、发型、刘海、耳朵、头饰（特写与所有景别必带）
   - `upper`: 领口、上衣、袖子、肩背饰物（中景与全景才带，严禁写裤子鞋子！）
   - `lower`: 裤子/裙摆、袜子、鞋履（仅全身/远景才带！）
   - `signature_anchor`: 该角色最醒目的唯一视觉标记（简短英文短语）
   - `monochrome_translation`: 若为黑白网点漫画，将发色/服色转译为黑白灰网点明度层次（如 "uninked pale hair, dark screentone pleated skirt, white haori"），不要出现 red/blue/pink 等彩色词；**若为全彩/水彩/水墨等非黑白漫画，必须在 `slots.canonical_palette` 与 `state_palettes` 中显式锁定具体的发色、瞳色与主服装颜色**（如 `"crimson red wuxia tunic with gold trim, dark brown wavy hair"`），同时在 `head`/`upper`/`lower` 与每条 `state_variants` 中保持 100% 一致，严禁含糊留白导致跨格串色！
   - `canonical_palette`: 非黑白模式下该角色默认形态的锁定主色板（发色 + 瞳色 + 主服装色，如 `"dark brown long wavy hair, crimson red martial tunic with gold sash"`；黑白模式可留空）。
   - `state_palettes`: 字典（与 `state_variants` 键一一对应），锁定每种换装/跨世界状态下的主服色与发色（如 `{"real_world": "dark brown wavy hair, navy-blue and gray tracksuit"}`），杜绝跨格服色漂移！
   - **【双世界/换装/变身角色铁律】**：凡涉及双世界或多身份的角色（例如现代校园现实 vs 古风武侠网游、日常便服 vs 战斗装甲），其基础 `slots.upper`、`slots.lower` 与 `signature_anchor` **严禁写入武器（刀/剑/法杖/枪）、盔甲或单世界古装/战袍**，仅保留跨世界恒定的五官、发型与日常基础特征；所有武器、战甲、古装、校服或宿舍休闲服必须严格隔离定义在各自的 `state_variants`（如 `game_avatar`、`real_world`）中，杜绝古代大刀穿帮到现代宿舍！
3. **严禁污染词与出版安全规范**：角色词槽中严禁写入人数标签（不要写 1girl/1boy/solo）、严禁写入动作表情或背景；所有体型与衣着描述必须采用健康、全年龄出版级漫画服饰语言（聚焦发型、眉眼、外衣剪裁与配饰），**严禁写入性暗示/身材夸张词汇（如 voluptuous、busty、cleavage、skimpy 等）或将未成年年龄与身材器官描写组合**，确保通过全平台绘图安全审核！
4. **年龄与状态差分（极重要！）**：若原著跨越不同年代或角色出现明显外观变化（如少年、老年、损毁/开机检修、特定校服/礼服、空洞命令模式等），必须在 `state_variants` 中用英文清晰定义每个关键差分，便于分镜准确调用。
5. **场景覆盖**：提炼全篇核心固定 `locations`（3–6 个），明确 `time_of_day`、光影方向与核心标志物，**不要强行合并结局高潮等标志性独立舞台**，保证跨格场景连贯且忠实原著。

【严格 JSON 输出格式】
{
  "title": "漫画标题",
  "subtitle": "话标题或副标题",
  "characters": [
    {
      "id": "char_xxx",
      "name": "角色中文/原名",
      "role_summary": "一句身份与性格核心",
      "gender_tag": "1boy 或 1girl 或 1other",
      "age_appearance": "约24岁青年男性",
      "slots": {
        "head": "英文头部特征",
        "upper": "英文上装特征",
        "lower": "英文下装鞋履特征",
        "signature_anchor": "唯一视觉锚点英文",
        "monochrome_translation": "黑白明度网点转译英文",
        "canonical_palette": "全彩模式锁定主服色与发色英文（黑白留空）"
      },
      "state_variants": {"可选状态名如 battle_damaged": "英文差分描述"},
      "state_palettes": {"可选状态名如 battle_damaged": "该状态锁定主服色与发色英文"}
    }
  ],
  "locations": [
    {
      "id": "loc_xxx",
      "name": "场景中文名",
      "time_of_day": "morning / afternoon / dusk / night / timeless",
      "lighting": "英文光影方向与氛围",
      "architecture_and_props": "英文具体建筑/地形/标志物",
      "danbooru_tags": "逗号分隔小写 Danbooru 场景标签",
      "monochrome_translation": "黑白高对比场景明度描述"
    }
  ]
}"""


PAGE_PLAN_SYSTEM_PROMPT = """你是顶级商业漫画连载的分镜导演（ネーム担当）。
请将输入的小说/剧本科学分配到指定总页数中，设计每一页的核心剧情推进、场景归属、情绪节奏（mood）与建议格数（1–5 格）。

【职业漫画分页法则】
1. **第 1 页强抓取**：若包含封面，第 1 页可为 1 格满页封面；若直接入戏，第 1 页必须立刻切入冲突或强悬念，绝不把整页浪费在枯燥设定旁白上。
2. **起承转合与溜め→解放（蓄势与爆发）**：高潮页前安排节奏紧凑或静默停顿的蓄势页；高潮页减少格数（1–3 格），留出大格冲击力。
3. **场景切换判定**：只要同一场景延续，`location_id` 必须与上一页**完全相同**；切换新地点时立即更换 `location_id`。
4. **页尾翻页钩子（Page-Turn Hook）**：每一页最后一格都必须留下动作未完、表情骤变、反转悬念或核心提问，驱使读者翻页。
5. **格数变化**：相邻页避免总是相同格数；高潮/视觉揭示用 1–3 格，对话/推进用 3–4 格，快节奏冲突用 4–5 格。
6. **忠实保留原著灵魂金句与名场面**：每一页必须从原著中提炼出 2–5 句最催泪/最具冲击力的**原句金句（`key_quotes`）**与核心道具/场景反转（不得平庸改写或擅自删改高潮结局地点！）。
7. **长文精编聚焦与因果自洽铁律**：当输入原文较长而目标页数有限（正文页均 > 1800 字/页）时，切勿走马观花塞进所有支线，必须果断聚焦于**单场完整起承转合的核心高潮戏**，写透人物冲突与因果闭环；**绝对禁止在后页台词或旁白中凭空提及前页从未出场过的人物、道具或礼物**！

【严格 JSON 输出格式】
{
  "pages": [
    {
      "page": 1,
      "panel_count": 3,
      "mood": "establishing / dialogue / action / reveal / climax / suspense / comedy / cover",
      "location_id": "loc_xxx",
      "summary": "2-3句具体可画面化的本页事件（写人物动作而非抽象心理）",
      "key_quotes": ["原著本页最关键的1-4句台词或旁白原句"],
      "page_turn_hook": "本页页尾制造的翻页悬念"
    }
  ]
}"""


PANEL_DIRECT_SYSTEM_PROMPT = """你是顶级商业漫画分镜导演，请为单页已确定好版式几何的每个画格编写精准的导演级分镜脚本。

【职业分镜硬性铁律】
1. **一格一事**：每格只承担 1 个清晰叙事动作或情绪转变，禁止把两件大事硬塞一格。
2. **景别与画格匹配**：
   - `role` 只能取: `establishing` / `scenery` / `full` / `medium` / `closeup` / `insert` / `impact` / `cover`
   - 大格/横长格/出血格优先给 `establishing`、`impact` 或关键全身戏；小格给 `closeup` 或 `insert`。
   - 严禁连续 3 格使用相同的 `role`！
   - 当本页 >= 4 格时，至少安排 1 格无人喘息格（`establishing`/`scenery`/`insert` 且 `character_ids` 为空），避免整页挤满大头对话！
   - 若本页发生场景切换（`scene_change: true`），第 1 格必须为 `establishing` 交代新环境！
3. **镜头与视线引导（打破 AI 直视镜头通病）**：
   - `gaze_direction` 默认使用 `looking at another` / `looking to the side` / `looking down` / `looking back` / `profile` / `from behind`，**只有页尾钩子或直击读者的爆发格才用 `looking at viewer`**！
4. **去旁白、原著灵魂金句保真、状态差分与留白预留**：
   - **忠实保留原著金句**：对白与关键旁白/遗书必须优先直接采用原著中最具文学张力与情感穿透力的原话（适度精炼为气泡长度），严禁把震撼人心的名台词改写成平淡套话！
   - **强制填写 `character_states` 与服色严禁冲突**：每当角色处于不同于默认外观的年龄段、装束或损毁/异常状态（如老年、少年、破损、校服、空洞命令模式等），**必须在 `character_states` 中显式指定对应角色档案里的状态键**（例如 `{"char_protagonist": "old_age"}`），绝不可留空！在全彩模式下，`action_and_expression` 中提及角色衣着时**必须严格遵守角色档案锁定的 `canonical_palette` / `state_palettes` 主服色**，严禁写出矛盾的主服装颜色！
   - **封面页铁律**：若本页为封面（`suggested_role: "cover"`），全页**仅允许 1 条** `kind: "title"` 短书名主标题（<= 14 字，置于上方天空留白区 `pos: [0.50, 0.14]`，严禁把超过 14 字的剧情长句设为 `title`！），以及**最多 1 条**极简副标题或底部短题记（**严格 <= 18 字**，必须使用 `kind: "narration"`, `inverted: true`, `pos: [0.50, 0.925]` 作为优雅半透明暗底杂志腰封条，绝不压主角脚面），**严禁在封面上放普通对白/低语气泡**！
   - **双人对话站位与同场景连贯铁律**：编排双人对话格时，尽量让**先开口的角色位于阅读方向上游**（LTR 站左、RTL 站右），自然契合读序且绝不跨人拉线；凡同一场景下的连续画格，**自动将 `include_prev_panel_ref` 设为 `true`** 以锁定光影、配角外貌与道具连贯！
   - **严禁引用未出场实体**：严禁在任何台词或旁白中提及前序画格从未登场、从未交代的人物、道具、礼物或地名，删减支线时必须将台词改写为完全独立自洽的表达！
   - **画面零文字铁律（极其重要！）**：在 `action_and_expression` 中**严禁要求画面绘出任何可读文字、英文按钮、游戏聊天窗文字、日文片假名拟声词、空白系统框，或悬浮在半空中的几何光块/UI 窗口**！室外与常规空间只描绘纯粹真实的物理世界、光影与人物；若画面中确实存在实体电脑显示器/手机屏幕，仅描述其玻璃屏面上柔和的环境光或极简虚化色块（严禁悬浮在屏幕之外的空中弹窗！），所有系统消息、私聊提示与拟声词一律通过 `texts` 在后期排版写植！
   - **黑底反白气泡节制（`inverted: true`）**：`inverted: true` 仅可用于时间转场黑框、封面腰封、沉痛低语或暗黑反派宣言，**严禁对白昼日常友好对话使用 `inverted: true`**！
   - **语言统一**：若作品语言为中文（`zh`），所有 `sfx` 拟声词必须使用地道中文漫画拟声词（如 `咔哒`、`当啷`、`啪嚓!!`、`滋滋——`、`嗤——`、`哗啦`），**严禁出现英文拟声词**（如 `bzzz`、`click`）！
   - 单格对白气泡尽量不超过 2 个，每个气泡简短有力（8–24 个汉字以内）；能用动作和眼神演出来的心理绝不写旁白；只有在抒情独白、时间跨越或遗书朗读时才用 `narration`。
   - 机械/电子/系统播报声（如机器人自检语音、命令模式提示）优先使用 `kind: "system_ui"` 并标明 `speaker`，以呈现冰冷的电子音质感。
   - **出版级影像节制与诗意改编**：若原小说含亲密/成人桥段，必须严格采用日本一流青年漫杂志（如《Afternoon》《Big Comic Spirits》）的含蓄电影化蒙太奇手法（剪影、夕阳天台微风、交握的指尖、泛红的侧脸、空茶杯等）来传递炽热情感，严禁任何露骨色情描写，既保持文学格调又确保全流程安全通过。
   - 有对白气泡的格，必须在 `bubble_headroom_hint` 写明该场景下**人物头顶或侧方的具体背景元素**（例如 "bright luminous shafts of light occupying the upper-left third above her shoulder"），以便后期嵌字不挡脸！
   - `texts` 中 `pos` 为归一化中心坐标 `[x, y]`（0.12..0.88），`tail_target` 为气泡尖指向说话人嘴部的坐标 `[x, y]`；气泡之间绝不重叠交叉。
   - `kind` 支持: `speech`（普通对话）、`shout`（爆裂怒吼/震惊）、`thought`（云朵心声）、`whisper`（虚线低语）、`narration`（方框旁白）、`system_ui`（电子/机械语音框）、`sfx`（拟声词）、`title`（封面标题）。

【严格 JSON 输出格式】
{
  "panels": [
    {
      "index_in_page": 1,
      "role": "establishing",
      "beat_summary": "本格推进的叙事点（中文）",
      "location_id": "loc_xxx 或 null",
      "character_ids": ["char_xxx"],
      "character_states": {},
      "camera_angle": "eye-level / low-angle / high-angle / birds-eye / dutch-angle / over-the-shoulder",
      "gaze_direction": "英文视线描述",
      "action_and_expression": "英文具体动作、肢体语言、面部微表情与站位（左/右/前景/背景）",
      "bubble_headroom_hint": "英文具体头顶/侧方留白环境元素，无气泡可留空",
      "include_prev_panel_ref": false,
      "texts": [
        {
          "kind": "speech",
          "speaker": "角色名",
          "text": "精炼对白文本",
          "pos": [0.26, 0.18],
          "tail_target": [0.58, 0.45],
          "inverted": false,
          "rotation": 0
        }
      ]
    }
  ]
}"""


def find_page_rhythm_problems(panels: list[PanelSpec], *, scene_change: bool) -> list[str]:
    """Validate professional manga pacing rules on a directed page (adapted from manga-editor-desu)."""
    problems: list[str] = []
    if not panels:
        return ["页面没有任何画格"]

    # Rule 1: Scene change must open with establishing
    if scene_change and panels[0].role not in (PanelRole.ESTABLISHING, PanelRole.COVER):
        problems.append(
            f"本页发生了场景切换，第 1 格必须为 establishing 交代新地点，当前却为 {panels[0].role.value}。"
        )

    # Rule 2: Pages with >=4 panels need at least 1 breathing/establishing/scenery/insert panel without crowded dialogue
    if len(panels) >= 4:
        has_breath = any(
            (p.role in (PanelRole.ESTABLISHING, PanelRole.SCENERY, PanelRole.INSERT) and len(p.character_ids) == 0)
            or p.role == PanelRole.SCENERY
            for p in panels
        )
        if not has_breath:
            problems.append(
                f"本页共 {len(panels)} 格但全部塞满人物，缺乏节奏喘息。请将其中至少 1 格设为无人物的 establishing / scenery / insert 格。"
            )

    # Rule 3: Avoid 3 consecutive panels with identical role
    for i in range(len(panels) - 2):
        if panels[i].role == panels[i + 1].role == panels[i + 2].role:
            problems.append(
                f"第 {i+1}、{i+2}、{i+3} 格连续 3 格都使用 {panels[i].role.value} 景别，缺乏远近景交替变化。"
            )
            break

    # Rule 4: Avoid every character panel staring directly at the camera
    char_panels = [p for p in panels if p.character_ids]
    if len(char_panels) >= 3:
        staring = sum(1 for p in char_panels if "looking at viewer" in p.gaze_direction.lower())
        if staring == len(char_panels):
            problems.append("本页所有人物格都在直视镜头（looking at viewer），请改用角色互视或侧视推进读感。")

    return problems


class NovelToMangaDirector:
    """End-to-end director turning novel prose into structured, compiled manga storyboards."""

    def __init__(self, llm: LLMProvider) -> None:
        self.llm = llm

    async def build_manifest(
        self,
        story_text: str,
        *,
        project_id: str,
        style: StyleSpec,
        target_pages: int = 4,
        include_cover: bool = False,
        cover_full_color: bool = False,
        title_override: str = "",
        language: str = "zh",
        reuse_bible_from: ProjectManifest | None = None,
    ) -> ProjectManifest:
        """Execute full Novel -> Bible -> Page Plan -> Polygon Storyboard -> Compiled Prompts pipeline.

        When `reuse_bible_from` is supplied (multi-chapter serialization), returning characters and
        locations strictly inherit their canonical IDs, visual slots, locked palettes, and existing
        reference sheets while allowing newly introduced characters/locations to be appended cleanly.
        """
        # 1) Extract Character & Location Bible (with optional previous-chapter bible inheritance)
        reuse_block = ""
        if reuse_bible_from is not None:
            prev_chars_summary = [
                {
                    "id": c.id,
                    "name": c.name,
                    "aliases": c.aliases,
                    "gender_tag": c.gender_tag,
                    "age_appearance": c.age_appearance,
                    "slots": c.slots.model_dump(),
                    "state_variants": c.state_variants,
                    "state_palettes": c.state_palettes,
                }
                for c in reuse_bible_from.characters
            ]
            prev_locs_summary = [
                {
                    "id": l.id,
                    "name": l.name,
                    "time_of_day": l.time_of_day,
                    "lighting": l.lighting,
                    "architecture_and_props": l.architecture_and_props,
                }
                for l in reuse_bible_from.locations
            ]
            reuse_block = (
                "\n\n【上一话已定型视觉圣经（连载跨话继承铁律！）】\n"
                "以下老角色与老场景已在上一话定型并生成三视图参考表。\n"
                "1. 凡在本话再次登场的老角色与老场景，**必须严格沿用其原有 `id` 与核心视觉特征/主色板**（不得改名另起新 ID！）；\n"
                "2. 如老角色在本话出现全新换装/新状态，可在其 `state_variants` 与 `state_palettes` 中增量追加新键；\n"
                "3. 仅对本话首次登场的新角色与新场景新增独立条目。\n"
                f"已有角色：{json.dumps(prev_chars_summary, ensure_ascii=False)}\n"
                f"已有场景：{json.dumps(prev_locs_summary, ensure_ascii=False)}"
            )

        bible_user = (
            f"目标风格：{style.name}（色彩模式：{style.color_mode.value}，类型：{style.genre_tone}）\n"
            f"目标语言：{language}{reuse_block}\n\n"
            f"【原始小说/大纲】\n{story_text.strip()}"
        )
        raw_bible = await self.llm.chat_text(BIBLE_SYSTEM_PROMPT, bible_user, json_mode=True, temperature=0.35)
        bible_data = extract_json_object(raw_bible)

        prev_char_by_id: dict[str, CharacterBible] = {}
        prev_char_by_name: dict[str, CharacterBible] = {}
        prev_loc_by_id: dict[str, LocationBible] = {}
        prev_loc_by_name: dict[str, LocationBible] = {}
        if reuse_bible_from is not None:
            for pc in reuse_bible_from.characters:
                prev_char_by_id[pc.id] = pc
                prev_char_by_name[pc.name.strip().lower()] = pc
                for al in pc.aliases:
                    if al.strip():
                        prev_char_by_name[al.strip().lower()] = pc
            for pl in reuse_bible_from.locations:
                prev_loc_by_id[pl.id] = pl
                prev_loc_by_name[pl.name.strip().lower()] = pl

        characters: list[CharacterBible] = []
        seen_char_ids: set[str] = set()
        for c in bible_data.get("characters", []):
            raw_slots = dict(c.get("slots") or {})
            new_slots = CharacterLayeredSlots(**raw_slots)
            new_sv = dict(c.get("state_variants") or {})
            new_sp = dict(c.get("state_palettes") or {})
            cid_raw = str(c["id"]).strip()
            cname_raw = str(c["name"]).strip()
            matched_prev = prev_char_by_id.get(cid_raw) or prev_char_by_name.get(cname_raw.lower())
            if matched_prev is not None:
                merged_slots = CharacterLayeredSlots(
                    head=matched_prev.slots.head or new_slots.head,
                    upper=matched_prev.slots.upper or new_slots.upper,
                    lower=matched_prev.slots.lower or new_slots.lower,
                    signature_anchor=matched_prev.slots.signature_anchor or new_slots.signature_anchor,
                    monochrome_translation=matched_prev.slots.monochrome_translation or new_slots.monochrome_translation,
                    canonical_palette=matched_prev.slots.canonical_palette or new_slots.canonical_palette,
                )
                merged_sv = {**matched_prev.state_variants, **new_sv}
                merged_sp = {**matched_prev.state_palettes, **new_sp}
                aliases = list(dict.fromkeys([*matched_prev.aliases, *(c.get("aliases") or [])]))
                if cname_raw and cname_raw != matched_prev.name and cname_raw not in aliases:
                    aliases.append(cname_raw)
                char_obj = CharacterBible(
                    id=matched_prev.id,
                    name=matched_prev.name,
                    aliases=aliases,
                    role_summary=c.get("role_summary") or matched_prev.role_summary,
                    gender_tag=matched_prev.gender_tag or c.get("gender_tag", "1girl"),
                    age_appearance=matched_prev.age_appearance or c.get("age_appearance", ""),
                    height_cm=matched_prev.height_cm,
                    slots=merged_slots,
                    state_variants=merged_sv,
                    state_palettes=merged_sp,
                    anime_anchor=matched_prev.anime_anchor,
                    lora_name=matched_prev.lora_name,
                    lora_trigger=matched_prev.lora_trigger,
                    lora_strength=matched_prev.lora_strength,
                    reference_sheet_path=matched_prev.reference_sheet_path,
                    reference_sheet_id=matched_prev.reference_sheet_id or f"ref-{matched_prev.id}",
                    state_reference_paths=dict(matched_prev.state_reference_paths),
                )
            else:
                char_obj = CharacterBible(
                    id=cid_raw,
                    name=cname_raw,
                    aliases=list(c.get("aliases") or []),
                    role_summary=c.get("role_summary", ""),
                    gender_tag=c.get("gender_tag", "1girl"),
                    age_appearance=c.get("age_appearance", ""),
                    slots=new_slots,
                    state_variants=new_sv,
                    state_palettes=new_sp,
                )
            if char_obj.id not in seen_char_ids:
                seen_char_ids.add(char_obj.id)
                characters.append(char_obj)

        locations: list[LocationBible] = []
        seen_loc_ids: set[str] = set()
        for loc in bible_data.get("locations", []):
            lid_raw = str(loc["id"]).strip()
            lname_raw = str(loc["name"]).strip()
            matched_loc = prev_loc_by_id.get(lid_raw) or prev_loc_by_name.get(lname_raw.lower())
            if matched_loc is not None:
                loc_obj = LocationBible(
                    id=matched_loc.id,
                    name=matched_loc.name,
                    time_of_day=loc.get("time_of_day") or matched_loc.time_of_day,
                    lighting=matched_loc.lighting or loc.get("lighting", ""),
                    architecture_and_props=matched_loc.architecture_and_props or loc.get("architecture_and_props", ""),
                    danbooru_tags=matched_loc.danbooru_tags or loc.get("danbooru_tags", ""),
                    monochrome_translation=matched_loc.monochrome_translation or loc.get("monochrome_translation", ""),
                    reference_sheet_paths=dict(matched_loc.reference_sheet_paths),
                    reference_sheet_id=matched_loc.reference_sheet_id or f"ref-{matched_loc.id}",
                )
            else:
                loc_obj = LocationBible(
                    id=lid_raw,
                    name=lname_raw,
                    time_of_day=loc.get("time_of_day", "day"),
                    lighting=loc.get("lighting", ""),
                    architecture_and_props=loc.get("architecture_and_props", ""),
                    danbooru_tags=loc.get("danbooru_tags", ""),
                    monochrome_translation=loc.get("monochrome_translation", ""),
                )
            if loc_obj.id not in seen_loc_ids:
                seen_loc_ids.add(loc_obj.id)
                locations.append(loc_obj)

        manifest = ProjectManifest(
            project_id=project_id,
            title=title_override or bible_data.get("title") or project_id,
            subtitle=bible_data.get("subtitle", ""),
            mode="novel2manga",
            language=language,
            style=style,
            source_story=story_text,
            characters=characters,
            locations=locations,
        )

        # 2) Plan Page Breakdown
        body_pages = max(1, target_pages - (1 if include_cover else 0))
        chars_per_body = len(story_text.strip()) / body_pages
        density_note = (
            f"\n【高密度长文本聚焦指令】当前原著约 {len(story_text.strip())} 字而正文仅 {body_pages} 页（约 {int(chars_per_body)} 字/页 > 1800），"
            f"请务必聚焦呈现 1 场完整连贯的核心高潮戏，切勿走马观花，并严禁台词提及未出场的道具或角色！\n"
            if chars_per_body > 1800
            else ""
        )
        plan_user = (
            f"目标总页数：{target_pages} 页（{'第 1 页为封面页（1格），第 2–' + str(target_pages) + ' 页为正文' if include_cover else '全部为正文页，第 1 页直接强抓取开场'}）\n"
            f"类型与节奏指导：{GENRE_DIRECTOR_GUIDANCE.get(style.genre_tone, GENRE_DIRECTOR_GUIDANCE['general'])}{density_note}\n\n"
            f"已确定角色列表：\n{json.dumps([{'id': c.id, 'name': c.name, 'role': c.role_summary} for c in characters], ensure_ascii=False)}\n\n"
            f"已确定场景列表：\n{json.dumps([{'id': l.id, 'name': l.name, 'time': l.time_of_day} for l in locations], ensure_ascii=False)}\n\n"
            f"【小说/大纲原文】\n{story_text.strip()}"
        )
        raw_plan = await self.llm.chat_text(PAGE_PLAN_SYSTEM_PROMPT, plan_user, json_mode=True, temperature=0.5)
        plan_data = extract_json_object(raw_plan)
        planned_pages = sorted(plan_data.get("pages", []), key=lambda x: int(x.get("page", 0)))
        if not planned_pages:
            raise RuntimeError("LLM page plan returned no pages.")

        # 3) Pre-assign non-repeating Polygon Templates deterministically, then direct pages in parallel!
        recent_templates: list[str] = []
        last_loc: str | None = None
        page_jobs: list[dict[str, Any]] = []
        for idx, pinfo in enumerate(planned_pages):
            page_no = int(pinfo.get("page", idx + 1))
            is_cover_page = include_cover and page_no == 1
            desired_count = 1 if is_cover_page else max(1, min(5, int(pinfo.get("panel_count", 3))))
            mood = "cover" if is_cover_page else str(pinfo.get("mood", "general"))
            loc_id = pinfo.get("location_id")
            if loc_id not in {l.id for l in locations}:
                loc_id = locations[0].id if locations else None
            scene_change = (not is_cover_page) and (last_loc is None or loc_id != last_loc)
            if not is_cover_page:
                last_loc = loc_id

            tpl_id = choose_template(
                desired_count,
                mood,
                last_template_id=recent_templates[-1] if recent_templates else None,
                recent_templates=recent_templates,
            )
            recent_templates.append(tpl_id)
            slots = materialize_template(tpl_id, style)
            page_jobs.append(
                {
                    "page_no": page_no,
                    "is_cover": is_cover_page,
                    "tpl_id": tpl_id,
                    "slots": slots,
                    "loc_id": loc_id,
                    "scene_change": scene_change,
                    "summary": str(pinfo.get("summary", "")),
                    "key_quotes": pinfo.get("key_quotes") or [],
                    "hook": str(pinfo.get("page_turn_hook", "")),
                    "prev_summary": planned_pages[idx - 1].get("summary", "") if idx > 0 else "",
                    "next_summary": planned_pages[idx + 1].get("summary", "") if idx + 1 < len(planned_pages) else "",
                }
            )

        sem = asyncio.Semaphore(4)

        async def _run_page(job: dict[str, Any]) -> PageSpec:
            async with sem:
                logger.info(f"Directing Page {job['page_no']}/{len(page_jobs)} [{job['tpl_id']}] ({len(job['slots'])} panels)...")
                directed_panels = await self._direct_single_page(
                    manifest=manifest,
                    page_no=job["page_no"],
                    page_summary=job["summary"],
                    key_quotes=job["key_quotes"],
                    page_hook=job["hook"],
                    location_id=job["loc_id"],
                    scene_change=job["scene_change"],
                    prev_summary=job["prev_summary"],
                    next_summary=job["next_summary"],
                    slots=job["slots"],
                    is_cover=job["is_cover"],
                )
                from ..core.models import ColorMode as _CM
                return PageSpec(
                    page=job["page_no"],
                    template_id=job["tpl_id"],
                    summary=job["summary"],
                    location_id=job["loc_id"],
                    scene_change=job["scene_change"],
                    page_turn_hook=job["hook"],
                    panels=directed_panels,
                    color_mode_override=(_CM.FULL_COLOR if (job["is_cover"] and cover_full_color) else None),
                )

        manifest.pages = sorted(
            await asyncio.gather(*(_run_page(j) for j in page_jobs)),
            key=lambda p: p.page,
        )

        # 4) Final compilation of all panel prompts & deterministic seeds
        self.recompile_all_prompts(manifest)
        return manifest

    async def _direct_single_page(
        self,
        *,
        manifest: ProjectManifest,
        page_no: int,
        page_summary: str,
        key_quotes: list[str] | None = None,
        page_hook: str,
        location_id: str | None,
        scene_change: bool,
        prev_summary: str,
        next_summary: str,
        slots: list[Any],
        is_cover: bool,
    ) -> list[PanelSpec]:
        layout_json = [
            {
                "index_in_page": s.index_in_page,
                "aspect_ratio": s.aspect_ratio,
                "area_share_pct": s.area_share_pct,
                "bleed": s.bleed,
                "suggested_role": "cover" if is_cover else s.suggested_role.value,
                "rect_px": list(s.rect),
            }
            for s in slots
        ]
        char_archive = [
            {
                "id": c.id,
                "name": c.name,
                "age": c.age_appearance,
                "anchor": c.slots.signature_anchor,
                "canonical_palette": c.slots.canonical_palette,
                "state_variants": c.state_variants,
                "state_palettes": c.state_palettes,
            }
            for c in manifest.characters
        ]
        source_excerpt = manifest.source_story.strip()[:14000]
        user_msg = (
            f"作品：《{manifest.title}》 第 {page_no} 页（语言：{manifest.language}，阅读方向：{manifest.style.reading_direction.value.upper()}）\n"
            f"题材节奏：{GENRE_DIRECTOR_GUIDANCE.get(manifest.style.genre_tone, GENRE_DIRECTOR_GUIDANCE['general'])}\n"
            f"本页场景 ID：{location_id}（是否场景切换：{'是，第1格须为 establishing' if scene_change else '否'}）\n"
            f"本页剧情概要：{page_summary}\n"
            + (f"本页必须优先保留的原著灵魂金句：{json.dumps(key_quotes, ensure_ascii=False)}\n" if key_quotes else "")
            + f"本页翻页钩子：{page_hook}\n"
            + (f"上一页剧情：{prev_summary}\n" if prev_summary else "")
            + (f"下一页衔接（只做铺垫不要提前画）：{next_summary}\n" if next_summary else "")
            + f"\n角色档案（若本页涉及年龄/状态/服装变化，必须在 panel.character_states 中填写对应 state_variants 键！）：\n"
            + f"{json.dumps(char_archive, ensure_ascii=False)}\n"
            + f"场景档案：\n{json.dumps([{'id': l.id, 'name': l.name, 'time': l.time_of_day} for l in manifest.locations], ensure_ascii=False)}\n\n"
            + f"已锁定版式画格（严格按 index_in_page 1..{len(slots)} 输出全部画格）：\n"
            + json.dumps(layout_json, ensure_ascii=False, indent=2)
            + (f"\n\n【原著参考原文（供精准提取原台词、核心道具与情绪细节）】\n{source_excerpt}" if source_excerpt else "")
        )

        # Up to 1 automatic retry if rhythm rules are violated
        panels: list[PanelSpec] = []
        for attempt in range(2):
            raw = await self.llm.chat_text(PANEL_DIRECT_SYSTEM_PROMPT, user_msg, json_mode=True, temperature=0.55)
            data = extract_json_object(raw)
            panels = self._hydrate_panels(page_no, slots, data.get("panels", []), location_id, manifest)
            problems = find_page_rhythm_problems(panels, scene_change=scene_change)
            if not problems or attempt == 1:
                break
            user_msg += "\n\n【上一次分镜稿未通过编辑部节奏校验，请按以下意见修正后重新输出完整 JSON】\n- " + "\n- ".join(problems)
        return panels

    def _hydrate_panels(
        self,
        page_no: int,
        slots: list[Any],
        raw_panels: list[dict[str, Any]],
        default_location_id: str | None,
        manifest: ProjectManifest,
    ) -> list[PanelSpec]:
        by_idx = {int(p.get("index_in_page", i + 1)): p for i, p in enumerate(raw_panels)}
        valid_chars = {c.id for c in manifest.characters}
        valid_locs = {l.id for l in manifest.locations}
        hydrated: list[PanelSpec] = []

        for slot in slots:
            item = by_idx.get(slot.index_in_page, {})
            role_str = str(item.get("role", slot.suggested_role.value)).lower().strip()
            try:
                role = PanelRole(role_str)
            except ValueError:
                role = slot.suggested_role

            loc_id = item.get("location_id", default_location_id)
            if loc_id not in valid_locs:
                loc_id = default_location_id if role not in (PanelRole.INSERT,) else None

            cids = [cid for cid in (item.get("character_ids") or []) if cid in valid_chars]
            if role == PanelRole.SCENERY:
                cids = []

            texts: list[TextOverlay] = []
            for tidx, t in enumerate(item.get("texts") or [], start=1):
                raw_txt = str(t.get("text", "")).strip()
                if not raw_txt:
                    continue
                is_cjk = manifest.language.lower().startswith(("zh", "ja")) or _contains_cjk(raw_txt)
                txt = normalize_cjk_punctuation(raw_txt, is_cjk=is_cjk)
                try:
                    kind = BubbleKind(str(t.get("kind", "speech")).lower().strip())
                except ValueError:
                    kind = BubbleKind.SPEECH
                pos = t.get("pos") or ([0.50, 0.17] if kind == BubbleKind.TITLE else [0.28, 0.18])
                try:
                    px_n = max(0.10, min(0.90, float(pos[0])))
                    py_n = max(0.10, min(0.90, float(pos[1])))
                except Exception:
                    px_n, py_n = (0.50, 0.17) if kind == BubbleKind.TITLE else (0.28, 0.18)
                tail = t.get("tail_target")
                parsed_tail: tuple[float, float] | None = None
                if kind not in (BubbleKind.NARRATION, BubbleKind.SFX, BubbleKind.TITLE) and isinstance(tail, list) and len(tail) == 2:
                    try:
                        parsed_tail = (max(0.05, min(0.95, float(tail[0]))), max(0.05, min(0.95, float(tail[1]))))
                    except Exception:
                        parsed_tail = None
                orient_override: TextOrientation | None = None
                inv_flag = bool(t.get("inverted", True if kind == BubbleKind.TITLE else False))
                # Defensive guardrail: never abuse inverted black speech bubbles for ordinary daytime dialogue in full-color mode
                if (
                    manifest.style.color_mode.value == "full_color"
                    and kind == BubbleKind.SPEECH
                    and inv_flag
                    and not any(
                        kw in (str(item.get("action_and_expression", "")) + str(item.get("beat_summary", ""))).lower()
                        for kw in ("dark", "nightmare", "ominous", "horror", "villain", "flashback", "shadow", "噩梦", "黑化", "反派")
                    )
                ):
                    inv_flag = False
                # Cover guard: never render >14-char plot hooks as huge cover TITLE; demote cleanly to horizontal bottom obi bar
                if role == PanelRole.COVER and kind == BubbleKind.TITLE and len(txt.replace("\n", "")) > 14:
                    kind = BubbleKind.NARRATION
                    inv_flag = True
                    orient_override = TextOrientation.HORIZONTAL
                    px_n, py_n = 0.50, 0.925
                    parsed_tail = None
                elif role == PanelRole.COVER and kind == BubbleKind.NARRATION:
                    orient_override = TextOrientation.HORIZONTAL
                    inv_flag = True
                    if py_n > 0.80:
                        px_n, py_n = 0.50, 0.925
                texts.append(
                    TextOverlay(
                        kind=kind,
                        speaker=str(t.get("speaker", "")),
                        text=txt,
                        pos=(px_n, py_n),
                        tail_target=parsed_tail,
                        orientation=orient_override,
                        inverted=inv_flag,
                        rotation=max(-35.0, min(35.0, float(t.get("rotation", 0.0)))),
                        reading_order=tidx,
                    )
                )

            # Filter character_states to valid keys on each character
            raw_states = item.get("character_states") or {}
            clean_states: dict[str, str] = {}
            if isinstance(raw_states, dict):
                for cid_s, sv_name in raw_states.items():
                    ch_obj = manifest.get_character(str(cid_s))
                    if ch_obj and str(sv_name) in (ch_obj.state_variants or {}):
                        clean_states[str(cid_s)] = str(sv_name)

            raw_prev_ref = bool(item.get("include_prev_panel_ref", False))
            if (
                not raw_prev_ref
                and hydrated
                and loc_id
                and role not in (PanelRole.COVER, PanelRole.INSERT)
            ):
                prev_p = hydrated[-1]
                if prev_p.location_id == loc_id and prev_p.role not in (PanelRole.COVER, PanelRole.INSERT):
                    # Auto-lock continuity across consecutive panels in the same location unless a shared character changed costume/world state
                    state_changed = any(
                        prev_p.character_states.get(cid_chk) != clean_states.get(cid_chk)
                        for cid_chk in (set(prev_p.character_ids) & set(cids))
                    )
                    if not state_changed:
                        raw_prev_ref = True

            hydrated.append(
                PanelSpec(
                    id=f"p{page_no}_{slot.index_in_page}",
                    page=page_no,
                    index_in_page=slot.index_in_page,
                    role=role,
                    polygon=slot.polygon,
                    rect=slot.rect,
                    bleed=slot.bleed,
                    gen_size=slot.gen_size,
                    aspect_ratio=slot.aspect_ratio,
                    beat_summary=str(item.get("beat_summary", "")),
                    location_id=loc_id,
                    character_ids=cids,
                    character_states=clean_states,
                    camera_angle=str(item.get("camera_angle", "eye-level")),
                    gaze_direction=str(item.get("gaze_direction", "looking at another")),
                    action_and_expression=str(item.get("action_and_expression", "")) or str(item.get("beat_summary", "")) or f"dramatic {role.value} manga scene",
                    bubble_headroom_hint=str(item.get("bubble_headroom_hint", "")),
                    include_prev_panel_ref=raw_prev_ref,
                    texts=texts,
                )
            )
        return hydrated

    @staticmethod
    def recompile_all_prompts(manifest: ProjectManifest, base_seed: int = 104729) -> None:
        """Compile natural + Danbooru + negative prompts and wire reference_ids & distinct seeds."""
        counter = 0
        for page in manifest.pages:
            for panel in page.panels:
                counter += 1
                if panel.seed <= 0:
                    panel.seed = (base_seed + counter * 7919) % (2**31 - 1)
                nat, dan, neg = compile_panel_prompts(panel, manifest)
                panel.prompt_natural = nat
                panel.prompt_danbooru = dan
                panel.negative_prompt = neg
                # Wire reference sheet IDs deterministically
                ref_ids: list[str] = []
                for cid in panel.character_ids:
                    ch = manifest.get_character(cid)
                    if ch and ch.reference_sheet_id:
                        ref_ids.append(ch.reference_sheet_id)
                if panel.location_id and panel.role != PanelRole.INSERT:
                    loc = manifest.get_location(panel.location_id)
                    if loc and loc.reference_sheet_id:
                        ref_ids.append(loc.reference_sheet_id)
                panel.reference_ids = ref_ids


def sanitize_slug(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_\u4e00-\u9fff-]+", "_", text.strip())
    return slug.strip("_")[:48] or "manga_project"
