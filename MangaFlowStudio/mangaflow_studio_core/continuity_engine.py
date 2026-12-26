"""Novel Semantic Parsing, Coreference Tracking & Cross-Panel Visual Continuity Engine.

Solves real-world comic adaptation discontinuities before and after panel generation:
  1. Chinese/English coreference, alias & parenthetical-name matching (e.g. `小王（男主·成年）` <-> `小王` / `他`,
     `爱尔莎` <-> `她` / `机器人`).
  2. Cross-panel state & carried-character continuity tracker (if a character collapses/shuts down and is
     brought for repair, that character stays in `character_ids` with explicit `character_states` instead of
     vanishing or being reduced to an opaque briefcase/box!).
  3. Per-panel location transition matching across all `manifest.locations` (never stuck on `locations[0]`).
  4. Prop & container consistency auditing across adjacent panels (catches conflicting container shapes like
     `protective storage case` vs `vintage cardboard box` on the same page).
  5. Continuity-aware prompt directives for both offline and LLM storyboard directors.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


# ============================================================================
# 1. Semantic Cue Patterns (Chinese + English)
# ============================================================================

_FLASHBACK_RE = re.compile(
    r"(?:回忆|监控|往事|当年|十年前|小时候|那年|曾记得|闪回|flashback|memory|security\s*cam|years?\s*ago)",
    re.I,
)

_COLLAPSE_OR_DAMAGE_RE = re.compile(
    r"(?:跪倒|倒地|昏迷|晕倒|一动不动|毫无响应|短路|烧毁|炸裂|瘫软|故障|关机|停机|损毁|休眠|失去意识|"
    r"collaps\w*|motionless|unconscious|shut\s*down|short[\s-]*circuit\w*|power(?:ed)?\s*off|damaged|broken\s*down|shatter\w*)",
    re.I,
)

_RECOVERY_RE = re.compile(
    r"(?:开机|苏醒|醒来|醒了|睁开眼|恢复正常|重获新生|已经修好|修好了|站起来|启动成功|"
    r"wakes?\s*up|awaken\w*|repaired|reboot\w*|power(?:ed)?\s*on|reviv\w*|recovered)",
    re.I,
)

_REPAIR_OR_CARRY_RE = re.compile(
    r"(?:修好|修理|维修|能修|帮.*修|求修|报废|换新|停止支持|主板|装回箱|抱着|背着|扛着|带着.*修|带着她|带着他|跑遍|"
    r"repair\w*|fix\s+(?:her|him)|service\s+counter|motherboard|carry(?:ing)?|discontinue\w*|scrap|spare\s+parts?)",
    re.I,
)

_PHYSICAL_SUBJECT_RE = re.compile(
    r"(?:修好她|修好他|修理她|维修她|救她|救他|她的主板|他的主板|她的躯体|把她|带她|抱她|换掉她|报废|"
    r"修不好|没必要修|停止支持|当然能修好|时光机|fix\s+her|repair\s+her|her\s+body|her\s+motherboard)",
    re.I,
)

_CONTAINER_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    ("storage_case", re.compile(r"\b(?:protective\s+)?(?:storage|carrying|pelican|hard|tactical|black|heavy)\s+case\b|维修箱|黑色手提箱|保护箱", re.I), "黑色手提维修箱 (storage case)"),
    ("briefcase", re.compile(r"\bbriefcase\b|公文包", re.I), "公文包 (briefcase)"),
    ("cardboard_box", re.compile(r"\b(?:vintage\s+|dusty\s+|old\s+)?cardboard\s+box\b|纸盒|备件盒|备件套组|包装盒", re.I), "复古纸盒/备件盒 (cardboard box)"),
    ("crate", re.compile(r"\b(?:wooden|metal|transport)\s+crate\b|木箱|运输箱", re.I), "大型运输箱 (crate)"),
    ("suitcase", re.compile(r"\bsuitcase\b|\bluggage\b|行李箱|拉杆箱", re.I), "行李箱 (suitcase)"),
    ("package_bag", re.compile(r"\b(?:parcel|package|duffel\s+bag|backpack)\b|包裹|大袋子|背包", re.I), "包裹/背包 (package/bag)"),
]

_STATE_PROMPT_VISIBLE_RE = re.compile(
    r"(?:motionless|shut\s*down|powered[\s-]*off|unconscious|eyes\s+closed|limp|collaps\w*|lying|resting\s+on|"
    r"in\s+his\s+arms|carried|cradl\w*|damaged|dimmed|broken|inert|dormant|slump\w*|休眠|闭眼|一动不动|怀抱|平放|昏迷|瘫软)",
    re.I,
)

_LOCATION_KEYWORD_HINTS: list[tuple[str, list[str]]] = [
    ("monorail", ["空轨", "地铁", "列车", "车厢", "通勤", "monorail", "train", "commute", "subway"]),
    ("office", ["办公室", "工位", "水房", "茶水间", "公司", "写字楼", "office", "pantry", "cubicle", "desk", "water dispenser"]),
    ("service_counter", ["总部", "柜台", "客服", "售后", "市政局", "服务台", "counter", "reception", "headquarters", "service"]),
    ("workshop", ["黑市", "地下", "机修", "维修铺", "零件", "工作台", "车库", "workshop", "black-market", "workbench", "garage", "repair shop"]),
    ("home", ["回家", "家门", "家里", "公寓", "客厅", "厨房", "卧室", "沙发", "茶杯", "玄关", "apartment", "kitchen", "living room", "sofa", "home", "doorway"]),
    ("scrapyard", ["垃圾场", "高崖", "深坑", "废墟", "废品", "scrapyard", "cliff", "landfill", "dump"]),
    ("meadow", ["草地", "旧宅", "天台", "阳光", "蓝天", "meadow", "grass", "rooftop", "old house"]),
    ("stage", ["舞台", "礼堂", "颁奖", "掌声", "话筒", "聚光灯", "stage", "auditorium", "spotlight", "award"]),
    ("street", ["街道", "雨夜", "霓虹", "夜街", "巷", "路灯", "alley", "street", "neon", "rain"]),
]

_ANDROID_ROLE_CUES = ("机器人", "女仆", "android", "robot", "机型", "型号", "pr3-7150", "芯片")

_CONTINUITY_LLM_DIRECTIVE = (
    "\n【剧情连贯、多人宽格构图与人设服装铁律（Continuity & Layout Guard）】\n"
    "1. **携带/求修角色绝不隐身或缩成小包裹**：当剧情描写主角带着受损/休眠/昏迷的角色四处求医或求修时，"
    "必须在对应每一格的 `character_ids` 中保留该角色，并在 `character_states` 标明状态（如 `shut_down_carried`），"
    "画面中**必须可见其真实身形**（如怀抱休眠角色、平放于维修台/担架），严禁把等身人形角色简化为一个手提黑箱或小包裹！\n"
    "2. **跨格道具外观与用途严格锁定**：同一页或相邻页若出现箱子/盒子/关键道具，必须在画面描述中写清具体材质、尺寸与用途"
    "（例如区分“休眠中的爱尔莎本人”与“独眼帕克珍藏的复古纸质绝版备件盒”），杜绝上下格道具莫名变形穿帮！\n"
    "3. **状态继承不回跳**：角色在第 N 格倒地/短路/受伤后，在明确出现修复或苏醒剧情之前，后续同时间线分格必须持续保持其受损/休眠视觉状态。\n"
    "4. **多人场景（>=3人）优先分宽格或拆双人切镜**：当单格同时出现 3 名及以上角色时，必须优先分配宽度 >= 页面有效宽度 60%、"
    "宽高比 >= 1.25 的横向宽格（如 `wide_crowd_4_asymmetric`、`cinematic_4_strips`、`slanted_action_3`），或拆分为两格更清爽的"
    "双人过肩/反应切镜；严禁将 3 人硬塞进狭小方格或竖格导致肩膀挤压与下半身服装被裁切！\n"
    "5. **多人画面强制保留核心服装剪裁锚点**：在 >=2 人同框的分镜提示词中，必须明确带出每位角色设定集中的标志性剪裁与配饰"
    "（如短裙/百褶裙长短、低胸/立领领口、全息发箍、AR眼镜、仿生义眼、机械关节），涉及短裙或下装亮点时应采用四分之三中全景（knee-up / mid-thigh）留足画面高度，禁止画成长裙或擅自添加未设定饰品。\n"
    "6. **多人对话视线交互锁定（严禁全员看镜头）**：凡 >=2 人对话或互动场景，必须在画面描述中明确指定每位角色的**头身朝向与视线目标**"
    "（例如“左侧小王侧身向右看、右侧老张侧身向左看向小王并挥手介绍、中间原点v7微转向左看向小王微笑”），呈现真实的三分之二侧颜交互感；除非是封面或刻意打破第四面墙，严禁所有角色像拍合照一样直勾勾盯向观众镜头！\n"
    "7. **保留科幻/全息角色材质反差**：若画面中同时存在普通写实手绘角色与全息/高光科技角色（如带发光全息发箍、半透明全息蕾丝、珠光纳米涂层的旗舰机器人），必须在提示词中保留其清透发光全息质感与珠光高光，禁止被统一的水彩纸纹抹成不透明哑光色块。\n"
    "8. **连续同场景背景与光影锁定（严禁跨格换房间/跳时间段）**：当相邻两格及以上属于同一连续场景（相同 `location_id` 且无明确时间跳跃）时，"
    "必须在这些分格的提示词中复用完全一致的**窗外天色/时间段、主光源色温（如暗靛蓝黎明前夜空 + 暖琥珀钨丝台灯）、墙面配色与核心家具陈设**，只改变机位与人物动作，严禁上一格是昏暗黎明、下一格突然变成明亮正午大太阳或换了完全不同的房间！\n"
    "9. **商业节奏与页数预算（严禁强行快进）**：小说漫改应遵循每页 **300–450 字** 的商业节奏，严禁将数千字长篇情感高潮硬压缩进 1–2 页；若一次只制作局部页数，必须依原著进度游标逐幕推进，绝不提前抢收大结局。\n"
    "10. **心理描写视觉化与静默呼吸格（Show, Don't Tell / 间 Ma）**：原著内心独白、愧疚、怀旧与情感拉扯必须拆出**空镜物象特写格（手部微颤、眼神特写、旧零件、冷茶、旧表）**并搭配柔边内心独白（`thought`）或无字呼吸格，每 2–3 页至少预留 1–2 格心理留白，禁止用大段硬框旁白替代画面情绪！\n"
    "11. **大跨度时间跳跃强制过渡桥（Time-Skip Bridge）**：当剧情发生跨年/跨十年/半个世纪跳跃或角色跨年龄段切换（如青年→暮年）时，"
    "**严禁在同一页紧邻两格硬切**！必须先安排独立的岁月流逝过渡格或整页过渡蒙太奇（如 `bridge_3_passage`：离别誓言 → 岁月变迁与执念蒙太奇 → 新时代外景建立格），再正式切入新时间线。\n"
    "12. **抗漂移人设铁律（Anti-Micro-Drift Design）**：设计常驻角色外观时，必须依靠**大块面结构与材质锚点**建立辨识度（如复古黄铜圆形耳部接口、球形机械肘/腕关节、发色剪裁、外套版型、义眼/眼镜），"
    "**严禁在常驻设定中加入低于 VAE 潜空间解析极限的微米级/亚 Token 级固定细节**（如颈部细接缝与微型指示灯、眼角泪痣、微小单侧耳钉、皮肤微字纹身/编号、复杂固定蕾丝暗纹）；若剧情确需展示内部接口或检修结构，仅在专属特写格临时呈现。\n"
    "13. **同场景服装袖长与双臂解剖锁定（Same-Scene Wardrobe / Sleeve-Length & Arm Anatomy Lock）**：同一连续场景内所有分格必须严格锁定每位角色的**服装袖长与上装剪裁**"
    "（`short-sleeved` 短袖 / `long-sleeved` 长袖 / `sleeveless` 无袖），严禁上一格短袖下一格变成无袖或长袖；同时必须明确左右双臂的自然连接走向（肩→上臂→肘→前臂→手掌），严禁出现缠绕粘连、多肘关节或错位断臂！"
)


def get_continuity_llm_directive() -> str:
    """Return canonical continuity guard instructions for LLM storyboard/bible prompts."""
    return _CONTINUITY_LLM_DIRECTIVE


# ============================================================================
# 2. Character Lexicon & Coreference Helpers
# ============================================================================

def _strip_parenthetical(name: str) -> str:
    s = re.sub(r"[（(][^）)]*[）)]", "", str(name or "")).strip()
    return s or str(name or "").strip()


def _normalize_char_dict(c: Any) -> dict[str, Any]:
    if isinstance(c, dict):
        return c
    if hasattr(c, "model_dump"):
        return c.model_dump(mode="json")
    return {
        "id": getattr(c, "id", ""),
        "name": getattr(c, "name", ""),
        "aliases": list(getattr(c, "aliases", []) or []),
        "role_summary": getattr(c, "role_summary", ""),
        "gender_tag": getattr(c, "gender_tag", "1girl"),
        "age_appearance": getattr(c, "age_appearance", ""),
        "slots": (
            c.slots.model_dump(mode="json")
            if hasattr(getattr(c, "slots", None), "model_dump")
            else dict(getattr(c, "slots", None) or {})
        ),
        "state_variants": dict(getattr(c, "state_variants", {}) or {}),
    }


def _normalize_loc_dict(loc: Any) -> dict[str, Any]:
    if isinstance(loc, dict):
        return loc
    if hasattr(loc, "model_dump"):
        return loc.model_dump(mode="json")
    return {
        "id": getattr(loc, "id", ""),
        "name": getattr(loc, "name", ""),
        "time_of_day": getattr(loc, "time_of_day", ""),
        "lighting": getattr(loc, "lighting", ""),
        "architecture_and_props": getattr(loc, "architecture_and_props", ""),
    }


def _normalize_panel_dict(pnl: Any) -> dict[str, Any]:
    if isinstance(pnl, dict):
        return pnl
    if hasattr(pnl, "model_dump"):
        return pnl.model_dump(mode="json")
    return {
        "id": getattr(pnl, "id", ""),
        "page": getattr(pnl, "page", 1),
        "index_in_page": getattr(pnl, "index_in_page", 1),
        "role": getattr(getattr(pnl, "role", "medium"), "value", getattr(pnl, "role", "medium")),
        "gaze_direction": getattr(pnl, "gaze_direction", "looking at another"),
        "rect": list(getattr(pnl, "rect", []) or []),
        "gen_size": list(getattr(pnl, "gen_size", []) or []),
        "beat_summary": getattr(pnl, "beat_summary", ""),
        "location_id": getattr(pnl, "location_id", None),
        "character_ids": list(getattr(pnl, "character_ids", []) or []),
        "character_states": dict(getattr(pnl, "character_states", {}) or {}),
        "action_and_expression": getattr(pnl, "action_and_expression", ""),
        "prompt_natural": getattr(pnl, "prompt_natural", ""),
        "texts": [
            t.model_dump(mode="json") if hasattr(t, "model_dump") else dict(t)
            for t in (getattr(pnl, "texts", []) or [])
        ],
    }


@dataclass
class CharacterLexiconEntry:
    char_id: str
    display_name: str
    base_name: str
    gender: str  # "male" | "female" | "other"
    match_tokens: list[str] = field(default_factory=list)
    english_tokens: list[str] = field(default_factory=list)
    is_android: bool = False
    is_age_variant: bool = False


def build_character_lexicon(characters: list[Any]) -> list[CharacterLexiconEntry]:
    """Build rich name/alias/gender/role lookup entries for every character in the bible."""
    entries: list[CharacterLexiconEntry] = []
    for raw_c in characters or []:
        c = _normalize_char_dict(raw_c)
        cid = str(c.get("id") or "").strip()
        if not cid:
            continue
        name = str(c.get("name") or cid).strip()
        base = _strip_parenthetical(name)
        g_raw = str(c.get("gender_tag") or "").lower()
        if "boy" in g_raw or "man" in g_raw or "male" in g_raw:
            gender = "male"
        elif "girl" in g_raw or "woman" in g_raw or "female" in g_raw:
            gender = "female"
        else:
            gender = "other"

        role_text = f"{name} {c.get('role_summary') or ''} {c.get('age_appearance') or ''}".lower()
        is_age_variant = any(k in cid.lower() or k in name for k in ("teen", "elder", "young", "old", "少年", "暮年", "童年", "老年"))
        is_android = any(k in role_text for k in _ANDROID_ROLE_CUES)

        tokens: list[str] = []
        for cand in [name, base, *(c.get("aliases") or [])]:
            cs = str(cand or "").strip()
            if len(cs) >= 2 and cs not in tokens:
                tokens.append(cs)
        # Extract quoted nicknames from role_summary, e.g. `同事称其“小王”` or `“原点v7”`
        for qm in re.finditer(r"[“「『\"]([\u4e00-\u9fffA-Za-z0-9_-]{2,8})[”」』\"]", str(c.get("role_summary") or "")):
            qval = qm.group(1).strip()
            if qval and qval not in tokens and qval not in ("天使姐姐", "那倒霉玩意"):
                tokens.append(qval)
        # Add short suffix for titled names like 独眼帕克 -> 帕克
        if len(base) == 4 and base.startswith("独眼"):
            tokens.append(base[2:])
        if base == "父亲":
            tokens.append("爸爸")

        # English ID tokens for matching prompt_natural (e.g. `elsa`, `xiaowang`, `xiao wang`, `parker`, `origin v7`)
        eng_tokens: list[str] = []
        cid_clean = re.sub(r"_(?:teen|elder|adult|young|old)$", "", cid.lower())
        if len(cid_clean) >= 3 and cid_clean not in ("char", "char_1", "char_2", "char_3"):
            eng_tokens.append(cid_clean)
            if cid_clean == "xiaowang":
                eng_tokens.append("xiao wang")
            elif cid_clean == "laozhang":
                eng_tokens.append("lao zhang")
            elif cid_clean == "origin_v7":
                eng_tokens.extend(["origin v7", "origin_v7"])
            elif "_" in cid_clean:
                eng_tokens.append(cid_clean.replace("_", " "))

        entries.append(
            CharacterLexiconEntry(
                char_id=cid,
                display_name=name,
                base_name=base,
                gender=gender,
                match_tokens=tokens,
                english_tokens=eng_tokens,
                is_android=is_android,
                is_age_variant=is_age_variant,
            )
        )
    return entries


def _match_speaker_to_char(speaker: str, lexicon: list[CharacterLexiconEntry]) -> CharacterLexiconEntry | None:
    sp = str(speaker or "").strip()
    if not sp:
        return None
    sp_base = _strip_parenthetical(sp)
    # Prefer non-age-variant primary characters unless speaker specifies age
    ordered = sorted(lexicon, key=lambda e: (e.is_age_variant, -len(e.base_name)))
    for entry in ordered:
        if sp == entry.display_name or sp == entry.base_name or sp_base == entry.base_name:
            return entry
    for entry in ordered:
        for tok in entry.match_tokens:
            if tok and (tok == sp or tok == sp_base or (len(tok) >= 2 and tok in sp)):
                return entry
    return None


def _prompt_mentions_char(prompt_text: str, entry: CharacterLexiconEntry) -> bool:
    low = str(prompt_text or "").lower()
    if not low:
        return False
    for tok in entry.match_tokens:
        if tok and tok.lower() in low:
            return True
    for etok in entry.english_tokens:
        if etok and re.search(rf"\b{re.escape(etok)}\b", low):
            return True
    return False


# ============================================================================
# 3. Cross-Panel Continuity State Tracker (Used by Planners & Auditors!)
# ============================================================================

@dataclass
class ContinuityTracker:
    """Stateful narrative tracker carried across sequential pages & panels."""

    lexicon: list[CharacterLexiconEntry]
    locations: list[dict[str, Any]]
    last_male_id: str | None = None
    last_female_id: str | None = None
    active_location_id: str | None = None
    char_states: dict[str, str] = field(default_factory=dict)  # char_id -> "shut_down_damaged" | "normal"
    carried_char_ids: set[str] = field(default_factory=set)
    recent_char_ids: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        # Initialize default primary leads (non-age-variant) for pronoun fallback
        for e in self.lexicon:
            if not e.is_age_variant:
                if e.gender == "male" and self.last_male_id is None:
                    self.last_male_id = e.char_id
                elif e.gender == "female" and self.last_female_id is None:
                    self.last_female_id = e.char_id
        if self.locations and self.active_location_id is None:
            self.active_location_id = str(self.locations[0].get("id") or "") or None

    def entry_by_id(self, cid: str) -> CharacterLexiconEntry | None:
        return next((e for e in self.lexicon if e.char_id == cid), None)

    def resolve_location(self, text: str, fallback_loc_id: str | None = None) -> str | None:
        """Pick the best-matching `LocationBible.id` for this beat, inheriting active location when unchanged."""
        if not self.locations:
            return fallback_loc_id or self.active_location_id
        low = str(text or "").lower()
        best_id: str | None = None
        best_score = 0

        for loc in self.locations:
            lid = str(loc.get("id") or "")
            lname = str(loc.get("name") or "").lower()
            larch = str(loc.get("architecture_and_props") or "").lower()
            score = 0
            if lname and lname in low:
                score += 6
            # Match 2-char location stems (e.g. "办公" in "现代办公区", "垃圾场" in "废墟垃圾场")
            for seg in re.findall(r"[\u4e00-\u9fff]{2,}", lname):
                if seg in low:
                    score += 4
            # Match semantic domain groups shared by both text and location metadata
            loc_meta = f"{lid.lower()} {lname} {larch}"
            for _group, kws in _LOCATION_KEYWORD_HINTS:
                if any(k in low for k in kws) and any(k in loc_meta for k in kws):
                    score += 3
            if score > best_score:
                best_score = score
                best_id = lid

        if best_id and best_score >= 3:
            self.active_location_id = best_id
            return best_id
        return fallback_loc_id or self.active_location_id or str(self.locations[0].get("id") or "")

    def resolve_panel_cast_and_state(
        self,
        text: str,
        *,
        speakers: list[str] | None = None,
        is_scenery: bool = False,
    ) -> tuple[list[str], dict[str, str], str]:
        """Resolve present character IDs, active `character_states`, and continuity visual hint for a beat."""
        if is_scenery:
            return [], {}, ""

        body = str(text or "")
        is_flashback = bool(_FLASHBACK_RE.search(body))
        matched: list[str] = []

        # 1. Explicit speakers first
        for sp in speakers or []:
            e = _match_speaker_to_char(sp, self.lexicon)
            if e and e.char_id not in matched:
                matched.append(e.char_id)

        # 2. Explicit name / alias mentions (prefer primary non-age-variant unless age cue matches)
        age_teen = bool(re.search(r"12岁|14岁|15岁|少年|童年|小时候|生日|校服|天台", body))
        age_elder = bool(re.search(r"五十年|耄耋|老人|首席科学家|舞台|求婚|衰老", body))
        ordered_lex = sorted(self.lexicon, key=lambda e: (e.is_age_variant, -len(e.base_name)))
        for entry in ordered_lex:
            if entry.is_age_variant:
                if ("teen" in entry.char_id or "少年" in entry.display_name) and not age_teen:
                    continue
                if ("elder" in entry.char_id or "暮年" in entry.display_name) and not age_elder:
                    continue
            if any(tok and tok in body for tok in entry.match_tokens):
                if entry.char_id not in matched:
                    matched.append(entry.char_id)

        # 3. Chinese / English pronoun coreference (`他` / `她` / `两人` / `他们` / `he` / `she`)
        if ("她" in body or re.search(r"\b(?:she|her)\b", body, re.I)) and self.last_female_id:
            if self.last_female_id not in matched:
                matched.append(self.last_female_id)
        if ("他" in body or re.search(r"\b(?:he|him|his)\b", body, re.I)) and self.last_male_id:
            if self.last_male_id not in matched:
                matched.append(self.last_male_id)
        if any(k in body for k in ("两人", "他们", "她们", "彼此", "一起")):
            for cid in (self.last_male_id, self.last_female_id):
                if cid and cid not in matched:
                    matched.append(cid)

        # 4. Track collapse / damage / recovery transitions (on main timeline, not flashbacks)
        if not is_flashback:
            if _RECOVERY_RE.search(body):
                for cid in list(self.char_states.keys()):
                    if cid in matched or not matched:
                        self.char_states[cid] = "normal"
                        self.carried_char_ids.discard(cid)
            elif _COLLAPSE_OR_DAMAGE_RE.search(body):
                # Attribute collapse to explicitly mentioned female/android or referenced character
                targets = [
                    cid
                    for cid in matched
                    if (ent := self.entry_by_id(cid)) is not None and (ent.is_android or ent.gender == "female")
                ] or ([self.last_female_id] if self.last_female_id else matched[:1])
                for tcid in targets:
                    if tcid:
                        self.char_states[tcid] = "shut_down_damaged"

            # If a damaged character is actively being taken/carried for repair, keep them accompanied!
            if _REPAIR_OR_CARRY_RE.search(body):
                for cid, st in list(self.char_states.items()):
                    if st == "shut_down_damaged":
                        self.carried_char_ids.add(cid)
                        if cid not in matched:
                            matched.append(cid)

        # Fallback: inherit most recent active character if none explicitly matched
        if not matched:
            if self.recent_char_ids:
                matched = [self.recent_char_ids[0]]
            elif self.lexicon:
                matched = [self.lexicon[0].char_id]

        # Update pronoun anchors
        for cid in matched:
            ent = self.entry_by_id(cid)
            if ent and not ent.is_age_variant:
                if ent.gender == "male":
                    self.last_male_id = cid
                elif ent.gender == "female":
                    self.last_female_id = cid
        self.recent_char_ids = list(matched)

        # Build panel `character_states` & visual continuity directive
        panel_states: dict[str, str] = {}
        hint_parts: list[str] = []
        if not is_flashback:
            for cid in matched:
                if self.char_states.get(cid) == "shut_down_damaged":
                    ent = self.entry_by_id(cid)
                    ename = ent.base_name if ent else cid
                    if cid in self.carried_char_ids:
                        panel_states[cid] = "shut_down_carried"
                        hint_parts.append(
                            f"CONTINUITY: {ename} is powered-off/motionless and physically brought along for repair — "
                            f"depict {ename} visibly carried in arms or resting on the workbench (eyes closed, limp), "
                            f"NEVER hidden inside a small briefcase or opaque bag."
                        )
                    else:
                        panel_states[cid] = "shut_down_damaged"
                        hint_parts.append(
                            f"CONTINUITY: {ename} is collapsed/powered-off (eyes closed, motionless)."
                        )

        return matched, panel_states, " ".join(hint_parts).strip()


# ============================================================================
# 4. Cross-Panel Semantic & Visual Continuity Auditor
# ============================================================================

def _detect_containers(text: str) -> list[tuple[str, str]]:
    """Return list of `(container_type, label_zh)` found in text."""
    hits: list[tuple[str, str]] = []
    seen: set[str] = set()
    for ctype, pat, label in _CONTAINER_PATTERNS:
        if pat.search(text or "") and ctype not in seen:
            seen.add(ctype)
            hits.append((ctype, label))
    return hits


_OUTFIT_TONE = re.compile(
    r"(?P<color>\b(?:red|blue|green|yellow|black|white|purple|pink|orange|brown|gray|grey|navy)\b|"
    r"[红蓝绿黄黑白紫粉橙棕灰]色?)\s*(?:色的|的|长袖|短袖|long.sleeved|short.sleeved)?\s*"
    r"(?:shirt|t-shirt|coat|jacket|dress|uniform|sweater|robe|blazer|hoodie|skirt|suit|"
    r"衬[衫衣]|上衣|外套|夹克|制服|校服|裙子|连衣裙|长裙|毛衣|长袍|西装|卫衣)", re.I,
)
_WORLD_CUES = {
    "古代": re.compile(r"古代|古风|皇宫|古城|中世纪|medieval|ancient palace|imperial palace", re.I),
    "未来": re.compile(r"赛博朋克|未来都市|星际飞船|太空站|cyberpunk|futuristic|spaceship|space station", re.I),
    "现代": re.compile(r"现代都市|现代公寓|现代校园|现代办公室|modern (?:city|apartment|school|office)", re.I),
}
_COLOR_ZH = dict(zip("red blue green yellow black white purple pink orange brown gray grey navy".split(),
                     "红蓝绿黄黑白紫粉橙棕灰灰蓝"))


def _outfit_tones(panel: dict[str, Any], cast: list[str], text: str) -> dict[str, str]:
    tones = panel.get("costume_colors") or panel.get("wardrobe_colors") or {}
    if isinstance(tones, dict) and tones:
        return {cid: str(tones[cid]).lower() for cid in cast if tones.get(cid)}
    if len(cast) != 1:
        return {}
    matches = set()
    for match in _OUTFIT_TONE.finditer(text):
        if re.search(r"(?:no|not|without|avoid|禁止|不要|没有|无)\s*$", text[:match.start()], re.I):
            continue
        color = match["color"].lower().rstrip("色")
        matches.add(_COLOR_ZH.get(color, color))
    return {cast[0]: matches.pop()} if len(matches) == 1 else {}


def _visual_frame(
    panel: dict[str, Any], project_dir: Path | None, mono: bool,
) -> dict[str, Any] | None:
    from .project_service import resolve_project_asset
    from .visual_qa_agent import load_qa_image, measure_panel_signal

    raw = panel.get("image_path")
    if project_dir is None:
        if not raw or not Path(raw).is_absolute():
            return None
        parent = Path(raw).parent
        project_dir = parent.parent if parent.name.lower() == "panels" else parent
    path = resolve_project_asset(project_dir, raw, [project_dir / "panels" / f"{panel.get('id')}.png"])
    if path is None or path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
        return None
    im = load_qa_image(path)
    if im is None:
        return None
    im.thumbnail((512, 512), Image.Resampling.LANCZOS)
    signal = measure_panel_signal(np.asarray(im), np.asarray(im.convert("L")))
    thumb = im.resize((96, 96), Image.Resampling.BILINEAR)
    rgb = np.asarray(thumb, dtype=np.float32)
    border = np.concatenate((rgb[:15].reshape(-1, 3), rgb[15:, :12].reshape(-1, 3), rgb[15:, -12:].reshape(-1, 3)))
    # Only compare a single subject's central garment against a stable background.
    torso = rgb[49:79, 32:64]
    low = np.asarray(thumb.convert("L").resize((16, 16)), dtype=np.float32)
    palette = np.bincount(((rgb // 43) @ np.array([36, 6, 1], dtype=np.float32)).astype(int).ravel(),
                          minlength=216) / (96 * 96)
    result = {
        "low": low, "palette": palette, "ambient": border.mean(0), "torso": np.median(torso, axis=(0, 1)),
        "signal": signal, "mono": mono, "source": None,
    }
    source = panel.get("redraw_source_path") or panel.get("source_panel_path") or panel.get("source_crop")
    if isinstance(source, (str, Path)) and source:
        src = resolve_project_asset(project_dir, source)
        if src and src != path and src.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
            original = load_qa_image(src)
            if original is not None:
                result["source"] = np.asarray(original.convert("L").resize((64, 64)), dtype=np.float32)
    return result


def _source_reuse(a: np.ndarray | None, b: np.ndarray | None) -> float:
    from .visual_qa_agent import normalized_correlation

    if a is None or b is None:
        return 0.0
    # Re-panelled vertical strips may overlap despite different filenames and aspect ratios.
    best = normalized_correlation(a, b)
    for n in range(12, 34):
        if a[-n:].std() >= 20 and b[:n].std() >= 20:
            best = max(best, normalized_correlation(a[-n:], b[:n]))
    return best


def _audit_visual_sequence(manifest: dict[str, Any], project_dir: Path | None, add_issue: Any) -> None:
    from .visual_qa_agent import _is_non_diegetic_cutaway, expects_monochrome, normalized_correlation

    previous = None
    outfits: dict[tuple[str, str], tuple[str, str]] = {}
    worlds: dict[str, tuple[str, str]] = {}
    for page in sorted(manifest.get("pages") or [], key=lambda pg: int(pg.get("page") or 1)):
        number = int(page.get("page") or 1)
        for panel in sorted(page.get("panels") or [], key=lambda p: int(p.get("index_in_page") or 0)):
            pid = str(panel.get("id") or "")
            loc = str(panel.get("location_id") or page.get("location_id") or "")
            cast = sorted(str(c) for c in panel.get("character_ids") or [])
            beat = str(panel.get("beat_summary") or "")
            context = " ".join(str(panel.get(k) or "") for k in
                               ("prompt_natural", "scene_environment_lock", "action_and_expression"))
            mono = expects_monochrome(manifest, panel, page)
            frame = _visual_frame(panel, project_dir, mono)
            if frame and mono and frame["signal"]["color_bleed"] and not frame["signal"]["low_information"]:
                add_issue(code="CONTINUITY_MONOCHROME_COLOR_BLEED", severity="high", page=number, panel_id=pid,
                          title=f"黑白分格串色（{pid}）", detail=f"高色度像素占比 {frame['signal']['chroma_ratio']:.1%}，与黑白预设冲突。",
                          suggestion="对该格去色并恢复灰阶网点，彩色扉页请显式设置本页例外。", target_step="render")
            if _is_non_diegetic_cutaway(panel) or _FLASHBACK_RE.search(beat) or page.get("page_mood") == "flashback":
                previous = None
                continue
            if _WARDROBE_CHANGE_RE.search(beat):
                outfits.clear()
                if previous and previous[0] != number:
                    previous = None
            if page.get("page_mood") == "time_bridge" or re.search(r"次日|翌日|第二天|多年后|next morning|years? later", beat, re.I):
                previous = None
                outfits.clear()
                worlds.clear()

            tones = _outfit_tones(panel, cast, context)
            for cid, color in tones.items():
                last = outfits.get((loc, cid))
                if last and color != last[1]:
                    add_issue(code="CONTINUITY_COSTUME_COLOR_DRIFT", severity="medium", page=number, panel_id=pid,
                              title=f"角色服色突变（{cid}）", detail=f"{last[0]} → {pid} 服色从{last[1]}变为{color}，未见换装过渡。",
                              suggestion="沿用角色服饰色板，若有换装请在分镜中交代。", target_step="prompts")
                outfits[loc, cid] = pid, color

            cues = [k for k, rx in _WORLD_CUES.items() if rx.search(context)]
            if loc and len(cues) == 1:
                old = worlds.get(loc)
                if old and old[1] != cues[0]:
                    add_issue(code="CONTINUITY_SCENE_WORLD_DRIFT", severity="high", page=number, panel_id=pid,
                              title=f"场景世界观突变（{pid}）", detail=f"同一地点 {loc} 从 {old[0]} 的{old[1]}设定切到{cues[0]}设定。",
                              suggestion="统一建筑年代和道具，若为穿越或转场请添加过渡格。", target_step="prompts")
                worlds[loc] = pid, cues[0]

            if frame is None or frame["signal"]["low_information"]:
                previous = None
                continue
            if previous is not None:
                old_pg, old_id, old_loc, old_cast, old_frame = previous
                same_scene = bool(loc and old_loc == loc)
                if old_pg == number:
                    corr = normalized_correlation(old_frame["low"], frame["low"])
                    overlap = _source_reuse(old_frame["source"], frame["source"])
                    palette = float(np.minimum(old_frame["palette"], frame["palette"]).sum())
                    # Coarse row profiles tolerate lateral camera movement in two-shots.
                    profile = normalized_correlation(old_frame["low"].mean(1), frame["low"].mean(1))
                    similar = (same_scene and cast == old_cast and len(cast) >= 2 and palette > 0.72
                               and profile > 0.80 and not mono)
                    if corr >= 0.94 or overlap >= 0.87 or similar:
                        evidence = (f"低频构图相关度 {corr:.2f}" if corr >= 0.94 else
                                    f"源裁切图或接缝重合区相关度 {overlap:.2f}" if overlap >= 0.87 else
                                    f"同组人物，色板重合 {palette:.0%}，纵向明暗分布相关度 {profile:.2f}")
                        add_issue(code="CONTINUITY_PANEL_CLONE_RISK", severity="high" if corr >= 0.97 else "medium",
                                  page=number, panel_id=pid, title=f"相邻格构图重复风险（{old_id} → {pid}）",
                                  detail=evidence + "，请核对是否为连续静止镜头。",
                                  suggestion="检查源图裁切范围，调整景别、动作或机位后重绘。")
                if same_scene and old_pg != number and mono == old_frame["mono"]:
                    ambient = float(np.linalg.norm(frame["ambient"] - old_frame["ambient"]))
                    if ambient > 115:
                        add_issue(code="CONTINUITY_SCENE_PALETTE_DRIFT", severity="medium", page=number, panel_id=pid,
                                  title=f"跨页环境色跳变（{old_id} → {pid}）", detail=f"同一地点 {loc} 的画面边缘平均 RGB 距离达 {ambient:.0f}。",
                                  suggestion="核对时间、光源和场景参考图，必要时统一环境色。", target_step="render")
                    if not tones and not mono and old_cast == cast and len(cast) == 1 and ambient < 35:
                        a, b = old_frame["torso"], frame["torso"]
                        if min(np.ptp(a), np.ptp(b)) > 50 and np.argmax(a) != np.argmax(b) and np.linalg.norm(a - b) > 110:
                            add_issue(code="CONTINUITY_COSTUME_COLOR_DRIFT", severity="medium", page=number, panel_id=pid,
                                      title=f"跨页服色疑似突变（{cast[0]}）", detail=f"{old_id} → {pid} 环境色稳定，单人画面躯干候选区主色改变。",
                                      suggestion="核对服装取样区和角色色板，锁定服色或标注换装。", target_step="render")
            previous = number, pid, loc, cast, frame


def audit_manifest_continuity(manifest_or_dict: Any, project_dir: Path | None = None) -> dict[str, Any]:
    """Run deep cross-panel novel-semantic & visual continuity checks across a ProjectManifest.

    Detects 5 high-impact continuity failures:
      1. `CONTINUITY_CARRIED_CHAR_AS_PROP`: A damaged/carried character is missing from `character_ids` and
         replaced with an ambiguous container/case/box in the prompt (e.g. hugging a black briefcase instead of Elsa!).
      2. `CONTINUITY_REFERENCED_CHAR_ABSENT`: Dialogue/beat discusses repairing/inspecting an accompanied
         character who is supposed to be present on-scene, yet that character is absent from `character_ids` & prompt.
      3. `CONTINUITY_PROP_CONTAINER_CONFLICT`: Adjacent panels on the same page describe visually inconsistent
         containers/boxes (e.g. `storage case` in panel 2 vs `cardboard box` in panel 4) risking reader confusion.
      4. `CONTINUITY_SPEAKER_NOT_IN_CAST`: Bubble `speaker` matches a bible character missing from `character_ids`.
      5. `CONTINUITY_CHARACTER_STATE_DRIFT`: A recently collapsed/shut-down character reappears in an immediately
         following main-timeline panel without reflecting their shut-down/damaged visual state.
    """
    if isinstance(manifest_or_dict, dict):
        chars_raw = manifest_or_dict.get("characters") or []
        locs_raw = manifest_or_dict.get("locations") or []
        pages_raw = manifest_or_dict.get("pages") or []
    else:
        chars_raw = getattr(manifest_or_dict, "characters", []) or []
        locs_raw = getattr(manifest_or_dict, "locations", []) or []
        pages_raw = getattr(manifest_or_dict, "pages", []) or []

    lexicon = build_character_lexicon(chars_raw)
    locations = [_normalize_loc_dict(l) for l in locs_raw]
    lex_by_id = {e.char_id: e for e in lexicon}

    issues: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str, str]] = set()

    def _add_issue(
        *,
        code: str,
        severity: str,
        page: int,
        panel_id: str,
        title: str,
        detail: str,
        suggestion: str,
        target_step: str = "storyboard",
    ) -> None:
        key = (code, panel_id, title)
        if key in seen_keys:
            return
        seen_keys.add(key)
        issues.append(
            {
                "id": f"cont_{code.lower()}_{panel_id}",
                "code": code,
                "severity": severity,  # "high" | "medium"
                "status": "warn",
                "category": "continuity",
                "page": page,
                "panel_id": panel_id,
                "title": title,
                "detail": detail,
                "suggestion": suggestion,
                "target_step": target_step,
                "target_id": panel_id,
            }
        )

    # Track character physical states across sequential pages/panels
    damaged_chars: dict[str, int] = {}  # char_id -> sequential panel index where damage occurred
    repair_arc_active = False
    seq_idx = 0

    sorted_pages = sorted(
        pages_raw,
        key=lambda p: int(p.get("page") if isinstance(p, dict) else getattr(p, "page", 0)),
    )

    for pg in sorted_pages:
        pg_num = int(pg.get("page") if isinstance(pg, dict) else getattr(pg, "page", 1))
        pg_panels_raw = (pg.get("panels") if isinstance(pg, dict) else getattr(pg, "panels", [])) or []
        ordered_panels = sorted(
            [_normalize_panel_dict(p) for p in pg_panels_raw],
            key=lambda p: int(p.get("index_in_page") or 0),
        )

        # Track container mentions per page to catch conflicting boxes/packages across panels on the same page
        page_containers: list[tuple[str, str, str, bool]] = []  # (panel_id, ctype, label, is_explicit_named_prop)

        for pnl in ordered_panels:
            seq_idx += 1
            pid = str(pnl.get("id") or f"p{pg_num}_{pnl.get('index_in_page', 1)}")
            beat = str(pnl.get("beat_summary") or "")
            prompt_nat = str(pnl.get("prompt_natural") or pnl.get("action_and_expression") or "")
            texts = pnl.get("texts") or []
            dialog_text = " ".join(str(t.get("text") or "") for t in texts if isinstance(t, dict))
            combined_zh = f"{beat} {dialog_text}"
            combined_all = f"{combined_zh} {prompt_nat}"
            cast_ids = [str(cid) for cid in (pnl.get("character_ids") or [])]
            char_states = dict(pnl.get("character_states") or {})
            is_flashback = bool(_FLASHBACK_RE.search(combined_zh))

            # Check 4: Dialogue speaker matches known character in bible but missing from character_ids
            # (Allow off-screen voiceover speakers on solo closeup/insert reaction shots when prompt doesn't depict them)
            panel_role = str(pnl.get("role") or "medium").lower()
            for t in texts:
                if not isinstance(t, dict):
                    continue
                bkind_l = str(t.get("kind") or "speech").lower()
                # Inner monologue / voiceover (`thought`) legitimately plays over memories, objects, or other characters!
                if bkind_l not in ("speech", "shout", "whisper"):
                    continue
                sp = str(t.get("speaker") or "").strip()
                matched_sp = _match_speaker_to_char(sp, lexicon)
                if matched_sp is not None and matched_sp.char_id not in cast_ids:
                    same_base_present = any(
                        (e := lex_by_id.get(cid)) is not None and e.base_name == matched_sp.base_name
                        for cid in cast_ids
                    )
                    if same_base_present:
                        continue
                    sp_in_prompt = _prompt_mentions_char(prompt_nat, matched_sp)
                    if panel_role in ("closeup", "insert", "scenery") and len(cast_ids) <= 1 and not sp_in_prompt:
                        continue
                    _add_issue(
                        code="CONTINUITY_SPEAKER_NOT_IN_CAST",
                        severity="medium",
                        page=pg_num,
                        panel_id=pid,
                        title=f"说话角色未纳入出场名单（{pid}）",
                        detail=f"第 {pg_num} 页 {pid} 对白说话人「{sp}」对应设定集角色「{matched_sp.display_name}」，但该格 character_ids 未包含此角色，生图时易漏画或跑偏外貌。",
                        suggestion=f"在步骤 3 将「{matched_sp.display_name}」勾选进 {pid} 的出场角色列表并重新编译提示词。",
                        target_step="storyboard",
                    )

            # Update timeline damage/recovery state
            if not is_flashback:
                if _RECOVERY_RE.search(combined_zh):
                    damaged_chars.clear()
                    repair_arc_active = False
                elif (m_dmg := _COLLAPSE_OR_DAMAGE_RE.search(combined_zh)) is not None:
                    # Handle both Chinese pre-nominal (`休眠停机的爱尔莎`) AND post-subject (`爱尔莎一动不动跪倒`)!
                    best_cid: str | None = None
                    after_text = combined_zh[m_dmg.end() : m_dmg.end() + 16]
                    m_de = re.match(r"[\u4e00-\u9fff]{0,5}的(.+)", after_text)
                    if m_de:
                        noun_after = m_de.group(1)
                        for e in lexicon:
                            if not e.is_age_variant and any(tok and noun_after.startswith(tok) for tok in e.match_tokens):
                                best_cid = e.char_id
                                break
                    if not best_cid:
                        before_text = combined_zh[: m_dmg.start()]
                        same_clause = re.split(r"[；;。！？!?，,：:]", before_text)[-1]
                        best_pos = -1
                        for e in lexicon:
                            if e.is_age_variant:
                                continue
                            for tok in e.match_tokens:
                                if not tok:
                                    continue
                                pos = same_clause.rfind(tok)
                                if pos > best_pos:
                                    best_pos = pos
                                    best_cid = e.char_id
                    cand_damaged: list[str] = [best_cid] if best_cid else []
                    if not cand_damaged:
                        cand_damaged = [
                            cid
                            for cid in cast_ids
                            if (e := lex_by_id.get(cid)) is not None and (e.is_android or e.gender == "female")
                        ][:1]
                    for dcid in cand_damaged:
                        damaged_chars.setdefault(dcid, seq_idx)
                    if cand_damaged:
                        repair_arc_active = True

            # Detect container/box mentions in prompt_natural or beat_summary
            containers = _detect_containers(f"{beat} {prompt_nat}")
            for ctype, clabel in containers:
                # Explicitly named collector/spare-parts gift box (e.g. PR3-7150 spare parts box) is legitimate
                is_named_spare_box = bool(
                    ctype == "cardboard_box"
                    and re.search(r"备件|spare\s+parts?|套组|藏品|PR3-7150|emblem|宣传画", combined_all, re.I)
                )
                page_containers.append((pid, ctype, clabel, is_named_spare_box))

            # Active repair / carry sequence checks (only on main timeline when a damaged character exists!)
            if not is_flashback and damaged_chars:
                is_repair_beat = bool(_REPAIR_OR_CARRY_RE.search(combined_zh) or _PHYSICAL_SUBJECT_RE.search(combined_zh))
                if is_repair_beat:
                    repair_arc_active = True

                for dcid, dmg_seq in list(damaged_chars.items()):
                    if seq_idx <= dmg_seq or (seq_idx - dmg_seq) > 6:
                        continue
                    dent = lex_by_id.get(dcid)
                    dname = dent.base_name if dent else dcid
                    char_in_cast = dcid in cast_ids
                    char_in_prompt = dent is not None and _prompt_mentions_char(prompt_nat, dent)

                    # Check 1: Carried/repaired character vanished & substituted with an opaque case/box/package!
                    if is_repair_beat and not char_in_cast and not char_in_prompt:
                        non_spare_containers = [
                            (ct, lbl)
                            for ct, lbl in containers
                            if not (ct == "cardboard_box" and re.search(r"备件|spare\s+parts?|套组", combined_all, re.I))
                        ]
                        if non_spare_containers:
                            _ct, clabel = non_spare_containers[0]
                            _add_issue(
                                code="CONTINUITY_CARRIED_CHAR_AS_PROP",
                                severity="high",
                                page=pg_num,
                                panel_id=pid,
                                title=f"携带角色被替换成模糊包裹（{pid}）",
                                detail=(
                                    f"第 {pg_num} 页 {pid} 承接前文带「{dname}」四处求修的剧情，但该格未将「{dname}」加入出场角色，"
                                    f"反而画成了「{clabel}」，读者极易误解为抱着普通包裹或与后格道具混淆。"
                                ),
                                suggestion=(
                                    f"将「{dname}」加入 {pid} 出场角色并绑定其参考图，画面直接展现主角怀抱休眠状态的「{dname}」"
                                    f"（或将她平放于前台/维修台），移除模糊的手提箱/包裹描写。"
                                ),
                                target_step="panels",
                            )
                        elif _PHYSICAL_SUBJECT_RE.search(combined_zh) and not re.search(r"备件|套组|藏品", combined_zh):
                            # Check 2: Physical subject of repair/inspection missing from cast & prompt!
                            _add_issue(
                                code="CONTINUITY_REFERENCED_CHAR_ABSENT",
                                severity="high",
                                page=pg_num,
                                panel_id=pid,
                                title=f"关键在场角色剧情断层（{pid}）",
                                detail=(
                                    f"第 {pg_num} 页 {pid} 处于带「{dname}」求修的连续场景且台词/剧情围绕修好「{dname}」展开，"
                                    f"但该格 character_ids 与提示词均未包含「{dname}」，造成角色凭空消失的连贯性断层。"
                                ),
                                suggestion=f"将休眠/受损状态的「{dname}」纳入 {pid}（如平放于工作台或由主角怀抱）并绑定其参考图。",
                                target_step="panels",
                            )

                    # Check 5: Character IS present in cast, yet prompt/state forgot they are still shut-down/damaged!
                    elif (char_in_cast or char_in_prompt) and (seq_idx - dmg_seq) <= 4:
                        st_val = str(char_states.get(dcid) or "").lower()
                        has_state_cue = bool(
                            st_val in ("shut_down", "shut_down_carried", "shut_down_damaged", "damaged", "maintenance_shell", "unconscious")
                            or _STATE_PROMPT_VISIBLE_RE.search(prompt_nat)
                        )
                        if prompt_nat.strip() and not has_state_cue:
                            _add_issue(
                                code="CONTINUITY_CHARACTER_STATE_DRIFT",
                                severity="medium",
                                page=pg_num,
                                panel_id=pid,
                                title=f"角色受损/休眠状态未延续（{pid}）",
                                detail=(
                                    f"「{dname}」在前序分格已进入倒地/停机受损状态且尚未修复，但第 {pg_num} 页 {pid} 的状态标记与提示词未体现其休眠/受损特征，"
                                    f"可能导致生图将其画成正常清醒站立而穿帮。"
                                ),
                                suggestion=f"在 {pid} 的 character_states 与提示词中明确保留「{dname}」闭眼休眠/待修状态。",
                                target_step="prompts",
                            )

        # Check 3: Conflicting container/package descriptions across panels on the same page!
        # Exclude briefcases carried as routine commuter accessory on non-repair panels unless paired with another box
        distinct_types: dict[str, tuple[str, str, bool]] = {}
        for c_pid, ctype, clabel, is_named_spare in page_containers:
            if ctype not in distinct_types:
                distinct_types[ctype] = (c_pid, clabel, is_named_spare)

        if len(distinct_types) >= 2:
            # Flag if at least one ambiguous non-spare container conflicts with another container on the same page!
            items = list(distinct_types.items())
            has_ambiguous_case = any(
                (not is_sp) and ct in ("storage_case", "package_bag", "crate", "suitcase")
                for ct, (_p, _l, is_sp) in items
            )
            if has_ambiguous_case:
                first_ct, (p1, l1, _sp1) = items[0]
                second_ct, (p2, l2, _sp2) = items[1]
                _add_issue(
                    code="CONTINUITY_PROP_CONTAINER_CONFLICT",
                    severity="high",
                    page=pg_num,
                    panel_id=p1,
                    title=f"同页箱包道具外观不一致（第 {pg_num} 页）",
                    detail=(
                        f"第 {pg_num} 页中，{p1} 描绘了「{l1}」，而同页 {p2} 出现了完全不同形态的「{l2}」；"
                        f"上下格容器造型冲突，读者极易误认为是同一个包裹发生了画面穿帮。"
                    ),
                    suggestion=(
                        f"核对 {p1} 与 {p2} 的道具语义：若其中一格本应展示被携带的角色本体，请直接画角色而非箱包；"
                        f"若确为两件不同物品，请在分镜与提示词中明确区分视觉语义与过渡。"
                    ),
                    target_step="storyboard",
                )

    if isinstance(manifest_or_dict, dict):
        visual_manifest = manifest_or_dict
    elif hasattr(manifest_or_dict, "model_dump"):
        visual_manifest = manifest_or_dict.model_dump(mode="json")
    else:
        visual_manifest = {}
    _audit_visual_sequence(visual_manifest, project_dir, _add_issue)
    high_count = sum(1 for i in issues if i["severity"] == "high")
    med_count = sum(1 for i in issues if i["severity"] == "medium")
    score = max(0, 100 - high_count * 22 - med_count * 10)
    return {
        "ok": len(issues) == 0,
        "score": score,
        "high_count": high_count,
        "medium_count": med_count,
        "issues_count": len(issues),
        "issues": issues,
        "summary": (
            "剧情语义与跨格连贯性校验通过（0 处异常）"
            if not issues
            else f"检测到 {len(issues)} 处剧情、道具或画面连贯性隐患（高优先 {high_count} 处 · 中优先 {med_count} 处）"
        ),
    }


def audit_style_consistency(
    manifest_or_dict: Any,
    wb_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Detect cross-panel art-style drift caused by mismatched LoRAs, sampler/CFG drift, or dropped CharRefs."""
    if isinstance(manifest_or_dict, dict):
        chars_raw = manifest_or_dict.get("characters") or []
        pages_raw = manifest_or_dict.get("pages") or []
    else:
        chars_raw = getattr(manifest_or_dict, "characters", []) or []
        pages_raw = getattr(manifest_or_dict, "pages", []) or []

    meta = wb_meta if isinstance(wb_meta, dict) else {}
    defaults = meta.get("defaults") if isinstance(meta.get("defaults"), dict) else {}
    panels_meta = meta.get("panels") if isinstance(meta.get("panels"), dict) else {}

    def _norm_loras(raw: Any) -> list[tuple[str, float]]:
        out: list[tuple[str, float]] = []
        for item in (raw or []):
            if not isinstance(item, dict) or item.get("enabled", True) is False:
                continue
            nm = str(item.get("name") or "").replace("\\", "/").split("/")[-1].strip().lower()
            st = round(float(item.get("strength") if item.get("strength") is not None else 0.7), 2)
            # Ignore CharRef v2 auto-attached LoRA when comparing base style LoRA stack
            if not nm or "charref" in nm or abs(st) < 1e-3:
                continue
            out.append((nm, st))
        return sorted(out)

    def_arch = str(defaults.get("architecture") or "").lower()
    def_loras = _norm_loras(defaults.get("loras"))
    def_sampler = str(defaults.get("sampler_name") or "").lower()
    def_cfg = float(defaults["cfg"]) if defaults.get("cfg") is not None else None

    char_has_ref: dict[str, bool] = {}
    char_by_id: dict[str, dict[str, Any]] = {}
    for rc in chars_raw:
        c = _normalize_char_dict(rc)
        cid = str(c.get("id") or "")
        rpath = str(c.get("reference_sheet_path") or "").strip()
        if cid:
            char_has_ref[cid] = bool(rpath)
            char_by_id[cid] = c

    style_raw = (
        manifest_or_dict.get("style")
        if isinstance(manifest_or_dict, dict)
        else getattr(manifest_or_dict, "style", None)
    )
    if isinstance(style_raw, dict):
        page_w = float(style_raw.get("page_width") or 1240)
        page_margin = float(style_raw.get("margin") or 44)
    else:
        page_w = float(getattr(style_raw, "page_width", 1240) or 1240)
        page_margin = float(getattr(style_raw, "margin", 44) or 44)
    usable_page_w = max(200.0, page_w - 2.0 * page_margin)

    _COSTUME_ANCHOR_RULES: list[tuple[re.Pattern[str], re.Pattern[str], str]] = [
        (
            re.compile(r"短裙|超短裙|mini[\s-]*skirt|short\s+(?:pleated\s+|flared\s+)?skirt", re.I),
            re.compile(r"短裙|mini[\s-]*skirt|miniskirt|short\s+(?:flared\s+|pleated\s+|maid\s+)?skirt|thigh[\s-]*high|knee[\s-]*up|above[\s-]*knee", re.I),
            "短裙剪裁（mini-skirt / short skirt）",
        ),
        (
            re.compile(r"全息.*发箍|女仆发箍|holographic.*headband", re.I),
            re.compile(r"发箍|headband|tiara", re.I),
            "全息女仆发箍（headband）",
        ),
        (
            re.compile(r"仿生.*义眼|红光.*义眼|bionic\s+eye", re.I),
            re.compile(r"义眼|bionic\s+eye|cybernetic\s+eye|mechanical\s+eye", re.I),
            "仿生义眼（bionic eye）",
        ),
    ]

    issues: list[dict[str, Any]] = []
    for pg in sorted(
        pages_raw,
        key=lambda p: int(p.get("page") if isinstance(p, dict) else getattr(p, "page", 0)),
    ):
        pg_num = int(pg.get("page") if isinstance(pg, dict) else getattr(pg, "page", 1))
        pg_panels = (pg.get("panels") if isinstance(pg, dict) else getattr(pg, "panels", [])) or []
        for rpnl in pg_panels:
            pnl = _normalize_panel_dict(rpnl)
            pid = str(pnl.get("id") or "")
            pm = panels_meta.get(pid) if isinstance(panels_meta.get(pid), dict) else {}
            p_arch = str(pm.get("architecture") or def_arch).lower()
            if pm:
                # Check 1: Style LoRA / Sampler / CFG parameter drift vs locked project defaults
                drifts: list[str] = []
                if def_loras and "loras" in pm:
                    p_loras = _norm_loras(pm.get("loras"))
                    if p_loras != def_loras:
                        drifts.append(f"画风 LoRA 不一致（当前 {p_loras or '空'} vs 项目锁定 {def_loras}）")
                if def_sampler and pm.get("sampler_name") and str(pm["sampler_name"]).lower() != def_sampler:
                    drifts.append(f"采样器偏移（{pm['sampler_name']} vs {def_sampler}）")
                if def_cfg is not None and pm.get("cfg") is not None and abs(float(pm["cfg"]) - def_cfg) > 0.6:
                    drifts.append(f"CFG 偏移（{pm['cfg']} vs {def_cfg}）")
                if drifts:
                    issues.append(
                        {
                            "id": f"style_drift_{pid}",
                            "code": "STYLE_PARAM_DRIFT",
                            "severity": "high",
                            "status": "warn",
                            "category": "continuity",
                            "page": pg_num,
                            "panel_id": pid,
                            "title": f"画风参数偏移预警（{pid}）",
                            "detail": f"第 {pg_num} 页 {pid} 渲染参数偏离项目锁定画风：{'；'.join(drifts)}，易导致角色线条与上色风格突变。",
                            "suggestion": f"在步骤 5 或右侧面板用项目默认画风 LoRA 与采样配置重新生成 {pid}。",
                            "target_step": "panels",
                            "target_id": pid,
                        }
                    )

                # Check 2: MOSS-Image panel with character_ids that have ref sheets on disk, yet rendered with 0 refs
                if p_arch == "moss_image" and "references" in pm:
                    cast_with_ref = [cid for cid in (pnl.get("character_ids") or []) if char_has_ref.get(cid)]
                    if cast_with_ref and not (pm.get("references") or []):
                        issues.append(
                            {
                                "id": f"style_missing_charref_{pid}",
                                "code": "STYLE_MISSING_CHARREF",
                                "severity": "high",
                                "status": "warn",
                                "category": "continuity",
                                "page": pg_num,
                                "panel_id": pid,
                                "title": f"角色参考图未挂载（{pid}）",
                                "detail": f"第 {pg_num} 页 {pid} 包含已建档角色 {cast_with_ref}，但上次渲染时未挂载任何 CharRef 设定参考图，容易引发五官与画风漂移。",
                                "suggestion": f"确保角色参考图已绑定并在步骤 5 重新渲染 {pid}。",
                                "target_step": "panels",
                                "target_id": pid,
                            }
                        )

            # Check 3: Wide-panel gen_size vs rect aspect-ratio squish (e.g. 1536x640 into 1152x564)
            rect = pnl.get("rect") or []
            gs = pnl.get("gen_size") or []
            gw = int(pm.get("width") or (gs[0] if len(gs) >= 2 else 0) or 0)
            gh = int(pm.get("height") or (gs[1] if len(gs) >= 2 else 0) or 0)
            if p_arch == "moss_image" and len(rect) == 4 and gw > 0 and gh > 0:
                rw, rh = float(rect[2]), float(rect[3])
                if rw > 0 and rh > 0:
                    rect_ar = rw / rh
                    gen_ar = gw / float(gh)
                    ar_ratio = max(gen_ar / rect_ar, rect_ar / gen_ar)
                    if (gh < 680 and rect_ar < 2.25) or (rect_ar >= 1.5 and ar_ratio > 1.16) or ar_ratio > 1.65:
                        issues.append(
                            {
                                "id": f"style_aspect_squish_{pid}",
                                "code": "STYLE_ASPECT_SQUISH",
                                "severity": "medium",
                                "status": "warn",
                                "category": "continuity",
                                "page": pg_num,
                                "panel_id": pid,
                                "title": f"生图分辨率比例失配（{pid}）",
                                "detail": (
                                    f"第 {pg_num} 页 {pid} 生图尺寸 {gw}x{gh}（宽高比 {gen_ar:.2f}）与画格框 {int(rw)}x{int(rh)}（宽高比 {rect_ar:.2f}）偏离较大或纵向像素过矮，"
                                    f"易导致人物头身比压扁与边缘重度裁切。"
                                ),
                                "suggestion": f"改用画格原生比例的 16px 对齐尺寸（如 1472x720）重新渲染 {pid}。",
                                "target_step": "panels",
                                "target_id": pid,
                            }
                        )

            # Check 4: Multi-character (>=3 chars) squeezed into a narrow panel slot (`CROWDED_PANEL_LAYOUT`)
            cast_ids = [str(cid) for cid in (pnl.get("character_ids") or []) if cid]
            if len(cast_ids) >= 3 and len(rect) == 4:
                rw, rh = float(rect[2]), float(rect[3])
                if rw > 0 and rh > 0:
                    w_ratio = rw / usable_page_w
                    rect_ar = rw / rh
                    if w_ratio < 0.58 or rect_ar < 1.18:
                        issues.append(
                            {
                                "id": f"crowded_panel_layout_{pid}",
                                "code": "CROWDED_PANEL_LAYOUT",
                                "severity": "medium",
                                "status": "warn",
                                "category": "continuity",
                                "page": pg_num,
                                "panel_id": pid,
                                "title": f"多人格构图偏窄易拥挤（{pid} · {len(cast_ids)}人）",
                                "detail": (
                                    f"第 {pg_num} 页 {pid} 同时出现 {len(cast_ids)} 名角色，但画格仅占页面宽度 {w_ratio:.0%}（{int(rw)}x{int(rh)}，宽高比 {rect_ar:.2f}），"
                                    f"易导致人物肩膀挤压、下半身标志服装被裁切以及 3 路 CharRef 注意力稀释。"
                                ),
                                "suggestion": f"建议将 {pid} 调整为更宽的横向格（占比 >= 62%，如 `wide_crowd_4_asymmetric` 或整行宽格），或拆分为两格双人切镜。",
                                "target_step": "storyboard",
                                "target_id": pid,
                            }
                        )

            # Check 5: Multi-character (>=2 chars) prompt omits key costume-cut anchors (e.g. short mini-skirt!)
            p_role = str(pnl.get("role") or "medium").lower()
            p_prompt = f"{pnl.get('prompt_natural') or ''} {pnl.get('action_and_expression') or ''}".strip()
            if len(cast_ids) >= 2 and p_prompt and p_role not in ("closeup", "insert", "scenery"):
                missing_anchors: list[str] = []
                for cid in cast_ids:
                    cobj = char_by_id.get(cid)
                    if not cobj:
                        continue
                    c_slots = cobj.get("slots") if isinstance(cobj.get("slots"), dict) else {}
                    c_desc = " ".join(
                        str(c_slots.get(k) or "") for k in ("head", "upper", "lower", "signature_anchor")
                    )
                    cname = _strip_parenthetical(str(cobj.get("name") or cid))
                    for bible_re, prompt_re, label in _COSTUME_ANCHOR_RULES:
                        if bible_re.search(c_desc) and not prompt_re.search(p_prompt):
                            missing_anchors.append(f"{cname}:{label}")
                if missing_anchors:
                    issues.append(
                        {
                            "id": f"multichar_costume_anchor_{pid}",
                            "code": "MULTICHAR_COSTUME_ANCHOR_MISSING",
                            "severity": "medium",
                            "status": "warn",
                            "category": "continuity",
                            "page": pg_num,
                            "panel_id": pid,
                            "title": f"多人格遗漏关键服装剪裁锚点（{pid}）",
                            "detail": (
                                f"第 {pg_num} 页 {pid} 为 {len(cast_ids)} 人同框画面，但提示词未显式声明设定集核心剪裁/配饰锚点："
                                f"{'、'.join(missing_anchors[:4])}；多角色生图时模型易发生短裙变长裙或配饰跑偏。"
                            ),
                            "suggestion": f"在 {pid} 提示词中显式补全上述剪裁锚点并采用 knee-up 四分之三景别重新渲染。",
                            "target_step": "prompts",
                            "target_id": pid,
                        }
                    )

            # Check 6: Multi-character dialogue panel lacking inter-character eye-line blocking (`DIALOGUE_GAZE_CAMERA_RISK`)
            pnl_texts = pnl.get("texts") or []
            has_speech_bubble = any(
                isinstance(t, dict)
                and str(t.get("kind") or "").lower() in ("speech", "shout", "whisper")
                and str(t.get("text") or "").strip()
                for t in pnl_texts
            )
            gaze_val = str(pnl.get("gaze_direction") or "looking at another").strip().lower()
            if len(cast_ids) >= 2 and has_speech_bubble and p_prompt and p_role not in ("cover", "scenery"):
                explicitly_staring_cam = (
                    gaze_val == "looking at viewer"
                    or bool(re.search(r"\blooking\s+at\s+(?:the\s+)?(?:viewer|camera)\b|面向镜头|直视镜头", p_prompt, re.I))
                )
                has_inter_gaze_cue = bool(
                    re.search(
                        r"(?:looking|staring|gazing)\s+(?:\w+\s+)?(?:at|toward|leftward|rightward|back|up\s+at|down\s+at|across|directly)\b|"
                        r"eye\s+contact\s+with|turned\s+(?:toward|left|right|three-quarter)|"
                        r"angled\s+(?:toward|left|right|three-quarter)|facing\s+(?:each\s+other|toward|left|right|three-quarter)|"
                        r"glance\s+at|glancing\s+at|speaking\s+to|gesturing\s+toward|pleading\s+(?:at|urgently)|"
                        r"reaching\s+(?:one\s+hand\s+|both\s+hands\s+)?(?:out\s+)?toward|leaning\s+(?:forward|toward|leftward|rightward)|"
                        r"embrac(?:ing|e)\b|hugging|wrapping\s+(?:both\s+of\s+)?(?:her|his)\s+arms\s+around|"
                        r"push(?:ing|es)?\s+.*across\s+the\s+counter|slid(?:ing|es)\s+.*toward|"
                        r"看向|望向|对视|侧身向|转向|看着|望着|朝向|相拥|抱住",
                        p_prompt,
                        re.I,
                    )
                )
                if explicitly_staring_cam or not has_inter_gaze_cue:
                    issues.append(
                        {
                            "id": f"dialogue_gaze_camera_risk_{pid}",
                            "code": "DIALOGUE_GAZE_CAMERA_RISK",
                            "severity": "medium",
                            "status": "warn",
                            "category": "continuity",
                            "page": pg_num,
                            "panel_id": pid,
                            "title": f"多人对话缺乏视线交互调度（{pid}）",
                            "detail": (
                                f"第 {pg_num} 页 {pid} 包含 {len(cast_ids)} 名角色对话，但提示词未明确指定角色彼此间的视线朝向与侧身角度"
                                f"（或存在看镜头描述），受正面三视图参考图牵引，易出现全员直盯观众镜头像拍合照的问题。"
                            ),
                            "suggestion": f"在 {pid} 提示词中明确左右角色的 3/4 侧身朝向与互相注视目标，并在负向词禁用 looking at viewer。",
                            "target_step": "prompts",
                            "target_id": pid,
                        }
                    )

    # Check 7: Same-scene consecutive panel lighting / time-of-day drift (`SCENE_LIGHTING_DRIFT`)
    _TIME_JUMP_RE = re.compile(
        r"次日|第二天|翌晨|天亮了|太阳升起|数小时后|几天后|多年后|next\s+morning|hours\s+later|days\s+later|years\s+later",
        re.I,
    )

    def _classify_lighting_regime(text: str) -> str:
        t = str(text or "")
        if re.search(r"golden[\s-]*sunset|amber[\s-]*sunset|crimson[\s-]*gold\s+sunset|amber[\s-]*slate\s+sunset|sunset\s+sky|dusk|黄昏|夕阳|残阳", t, re.I):
            return "dusk_sunset"
        if re.search(
            r"pre[\s-]*dawn|violet[\s-]*indigo|indigo\s+night|nighttime|midnight|dark\s+apartment|moonlight|tungsten\s+desk[\s-]*lamp|深夜|黑夜|黎明前|台灯下|昏暗|月光",
            t,
            re.I,
        ):
            return "dark_pre_dawn_or_night"
        if re.search(
            r"sunbeams|bright\s+sunlit|morning\s+sun|daylight|bright\s+daytime|noon|blue\s+sky|sunny|晨光斜照|明亮|阳光明媚|正午|蔚蓝天空|cool\s+pale\s+silver[\s-]*blue\s+dawn\s+light",
            t,
            re.I,
        ):
            return "bright_daylight"
        return ""

    prev_scene_loc = ""
    prev_scene_regime = ""
    prev_scene_pid = ""
    for pg in sorted(
        pages_raw,
        key=lambda p: int(p.get("page") if isinstance(p, dict) else getattr(p, "page", 0)),
    ):
        pg_num = int(pg.get("page") if isinstance(pg, dict) else getattr(pg, "page", 1))
        pg_panels = (pg.get("panels") if isinstance(pg, dict) else getattr(pg, "panels", [])) or []
        for rpnl in pg_panels:
            pnl = _normalize_panel_dict(rpnl)
            pid = str(pnl.get("id") or "")
            beat_txt = f"{pnl.get('beat_summary') or ''} {pnl.get('prompt_natural') or ''}"
            is_fb = bool(_FLASHBACK_RE.search(beat_txt))
            loc_id = str(pnl.get("location_id") or "").strip()
            regime = _classify_lighting_regime(pnl.get("prompt_natural") or pnl.get("action_and_expression") or "")
            if is_fb or not loc_id:
                prev_scene_loc = ""
                prev_scene_regime = ""
                prev_scene_pid = ""
                continue
            if (
                prev_scene_loc == loc_id
                and prev_scene_regime
                and regime
                and regime != prev_scene_regime
                and not _TIME_JUMP_RE.search(str(pnl.get("beat_summary") or ""))
            ):
                issues.append(
                    {
                        "id": f"scene_lighting_drift_{pid}",
                        "code": "SCENE_LIGHTING_DRIFT",
                        "severity": "medium",
                        "status": "warn",
                        "category": "continuity",
                        "page": pg_num,
                        "panel_id": pid,
                        "title": f"同场景跨格光影/背景跳变（{prev_scene_pid} → {pid}）",
                        "detail": (
                            f"第 {pg_num} 页 {prev_scene_pid}（{prev_scene_regime}）与紧邻的同场景 {pid}（{regime}）共用场景 `{loc_id}` 且无时间跳跃，"
                            f"但提示词光影/时段发生跳变，容易导致上下格像换了不同房间或不同时间段。"
                        ),
                        "suggestion": f"在 {prev_scene_pid} 与 {pid} 中锁定完全一致的窗外天色、主光源色温与核心家具陈设（如统一使用 `scene_environment_lock`）。",
                        "target_step": "prompts",
                        "target_id": pid,
                    }
                )
            prev_scene_loc = loc_id
            prev_scene_regime = regime or prev_scene_regime
            prev_scene_pid = pid

    # Check 8: Story pacing over-compression (`PACING_OVERCOMPRESSED`)
    source_story = str(
        (manifest_or_dict.get("source_story") if isinstance(manifest_or_dict, dict) else getattr(manifest_or_dict, "source_story", ""))
        or ""
    )
    source_chars = len(re.sub(r"\s+", "", source_story))
    sorted_pages_all = sorted(
        pages_raw,
        key=lambda p: int(p.get("page") if isinstance(p, dict) else getattr(p, "page", 0)),
    )
    story_pages = [
        pg for pg in sorted_pages_all
        if not (
            len((pg.get("panels") if isinstance(pg, dict) else getattr(pg, "panels", [])) or []) == 1
            and str(_normalize_panel_dict(((pg.get("panels") if isinstance(pg, dict) else getattr(pg, "panels", [])) or [{}])[0]).get("role") or "").lower() == "cover"
        )
    ]
    if source_chars >= 2200 and len(story_pages) >= 3:
        cpp = source_chars / float(len(story_pages))
        if cpp > 520.0:
            rec_pgs = max(len(story_pages) + 2, int(round(source_chars / 380.0)))
            issues.append(
                {
                    "id": "pacing_overcompressed_project",
                    "code": "PACING_OVERCOMPRESSED",
                    "severity": "medium",
                    "status": "warn",
                    "category": "pacing",
                    "page": 1,
                    "panel_id": "",
                    "title": f"全篇节奏过度压缩（平均 {int(round(cpp))} 字/页）",
                    "detail": (
                        f"原著正文约 {source_chars} 字，当前仅分配 {len(story_pages)} 页（约 {int(round(cpp))} 字/页），"
                        f"显著超过商业漫改建议区间（300–450 字/页），容易导致情节走马观花、心理铺垫不足与情绪仓促收尾。"
                    ),
                    "suggestion": f"建议先运行「步骤 2.5 改编总纲与页数预算」，将全篇扩编至约 {rec_pgs} 页并补足心理蒙太奇与转场过渡页。",
                    "target_step": "storyboard",
                    "target_id": "",
                }
            )

    # Check 9: Missing psychological / silent breathing panels (`PSYCHOLOGICAL_BREATH_MISSING`)
    if source_chars >= 2200 and len(story_pages) >= 4:
        no_breath_streak = 0
        streak_start_pg = 0
        for pg in story_pages:
            pg_num = int(pg.get("page") if isinstance(pg, dict) else getattr(pg, "page", 1))
            pg_panels = [_normalize_panel_dict(rp) for rp in ((pg.get("panels") if isinstance(pg, dict) else getattr(pg, "panels", [])) or [])]
            has_breath = False
            for pnl in pg_panels:
                role_l = str(pnl.get("role") or "").lower()
                txts = [t for t in (pnl.get("texts") or []) if isinstance(t, dict) and str(t.get("text") or "").strip()]
                has_thought = any(str(t.get("kind") or "").lower() == "thought" for t in txts)
                if len(txts) == 0 or has_thought or role_l in ("insert", "scenery"):
                    has_breath = True
                    break
            if has_breath:
                no_breath_streak = 0
                streak_start_pg = 0
            else:
                if no_breath_streak == 0:
                    streak_start_pg = pg_num
                no_breath_streak += 1
                if no_breath_streak == 4:
                    issues.append(
                        {
                            "id": f"psychological_breath_missing_p{streak_start_pg}_{pg_num}",
                            "code": "PSYCHOLOGICAL_BREATH_MISSING",
                            "severity": "medium",
                            "status": "warn",
                            "category": "pacing",
                            "page": pg_num,
                            "panel_id": "",
                            "title": f"连续 {no_breath_streak} 页缺乏心理呼吸格（第 {streak_start_pg}–{pg_num} 页）",
                            "detail": (
                                f"第 {streak_start_pg} 至 {pg_num} 页全为高密度对话/说明旁白格，没有任何无字静默空镜、物象特写（insert/scenery）"
                                f"或柔边内心独白（thought），原著的心理拉扯与情绪留白难以在漫画语言中呼吸。"
                            ),
                            "suggestion": "建议穿插 `psych_5_montage` 心理蒙太奇页，并每 2–3 页预留 1–2 格无字特写或柔边内心独白格。",
                            "target_step": "storyboard",
                            "target_id": f"page_{pg_num}",
                        }
                    )

    # Check 10: Abrupt multi-decade / cross-era time-skip without transition bridge (`ABRUPT_TIME_SKIP_NO_BRIDGE`)
    _MAJOR_SKIP_RE = re.compile(
        r"五十年后|几十年后|半个世纪|十几年后|数十年后|二十年后|三十年后|50\s*years?\s*later|decades?\s+later|half\s+a\s+century\s+later",
        re.I,
    )
    _BRIDGE_CUE_RE = re.compile(
        r"过渡|岁月|变迁|漫漫|时光流逝|年复一年|montage|time[\s-]*bridge|passage\s+of\s+time|years\s+passing",
        re.I,
    )
    for pg in sorted_pages_all:
        pg_num = int(pg.get("page") if isinstance(pg, dict) else getattr(pg, "page", 1))
        tpl_l = str((pg.get("template_id") if isinstance(pg, dict) else getattr(pg, "template_id", "")) or "").lower()
        pg_mood = str((pg.get("page_mood") if isinstance(pg, dict) else getattr(pg, "page_mood", "")) or "").lower()
        if tpl_l == "bridge_3_passage" or pg_mood == "time_bridge":
            continue
        pg_panels = [_normalize_panel_dict(rp) for rp in ((pg.get("panels") if isinstance(pg, dict) else getattr(pg, "panels", [])) or [])]
        for idx_p in range(1, len(pg_panels)):
            prev_p = pg_panels[idx_p - 1]
            cur_p = pg_panels[idx_p]
            prev_role = str(prev_p.get("role") or "").lower()
            prev_txt = f"{prev_p.get('beat_summary') or ''} {prev_p.get('prompt_natural') or ''}"
            if prev_role == "scenery" or _BRIDGE_CUE_RE.search(prev_txt):
                continue
            cur_txts = " ".join(str(t.get("text") or "") for t in (cur_p.get("texts") or []) if isinstance(t, dict))
            cur_all = f"{cur_p.get('beat_summary') or ''} {cur_p.get('prompt_natural') or ''} {cur_txts}"
            prev_chars = {str(c).lower() for c in (prev_p.get("character_ids") or [])}
            cur_chars = {str(c).lower() for c in (cur_p.get("character_ids") or [])}
            age_leap = any(
                c.endswith("_elder") and c[:-6] in prev_chars and c not in prev_chars
                for c in cur_chars
            )
            major_skip_txt = bool(_MAJOR_SKIP_RE.search(cur_all)) and (
                str(prev_p.get("location_id") or "") != str(cur_p.get("location_id") or "")
                or age_leap
            )
            if age_leap or major_skip_txt:
                pid = str(cur_p.get("id") or "")
                prev_pid = str(prev_p.get("id") or "")
                issues.append(
                    {
                        "id": f"abrupt_time_skip_no_bridge_{pid}",
                        "code": "ABRUPT_TIME_SKIP_NO_BRIDGE",
                        "severity": "high",
                        "status": "warn",
                        "category": "pacing",
                        "page": pg_num,
                        "panel_id": pid,
                        "title": f"跨时代时间跳跃缺少过渡桥（{prev_pid} → {pid}）",
                        "detail": (
                            f"第 {pg_num} 页 {prev_pid} 与紧邻的 {pid} 在同一页内直接发生跨数十年/跨年龄段硬切（如青年直接跳至暮年与新场景），"
                            f"中间缺乏岁月变迁蒙太奇或新场景建立过渡页，读者会感到结局或转折十分突兀。"
                        ),
                        "suggestion": f"建议在 {prev_pid} 与 {pid} 之间插入独立过渡页（`bridge_3_passage` 模板 + `page_mood='time_bridge'`），用 3 格宽画幅呈现时光流逝与角色变迁后再切入新时期。",
                        "target_step": "storyboard",
                        "target_id": pid,
                    }
                )

    # Check 11: Same-Scene Wardrobe / Sleeve-Length Lock Audit (`SAME_SCENE_WARDROBE_SLEEVE_DRIFT`)
    # Catches both (a) panel prompt contradicting the character template's locked sleeve length
    # and (b) adjacent same-scene panels drifting between short-sleeved / long-sleeved / sleeveless!
    char_sleeve_locks: dict[str, dict[str, Any]] = {}
    for cid, cobj in char_by_id.items():
        char_sleeve_locks[cid] = extract_character_sleeve_lock(cobj)

    scene_char_sleeve_state: dict[tuple[str, str], tuple[str, str]] = {}  # (loc_id, cid) -> (sleeve_regime, prev_pid)
    for pg in sorted_pages_all:
        pg_num = int(pg.get("page") if isinstance(pg, dict) else getattr(pg, "page", 1))
        pg_panels = [_normalize_panel_dict(rp) for rp in ((pg.get("panels") if isinstance(pg, dict) else getattr(pg, "panels", [])) or [])]
        for pnl in pg_panels:
            pid = str(pnl.get("id") or "")
            loc_id = str(pnl.get("location_id") or "").strip()
            beat_txt = str(pnl.get("beat_summary") or "")
            prompt_txt = f"{pnl.get('prompt_natural') or ''} {pnl.get('action_and_expression') or ''}".strip()
            combined_ctx = f"{beat_txt} {prompt_txt}"
            is_fb = bool(_FLASHBACK_RE.search(combined_ctx))
            has_wardrobe_change = bool(_WARDROBE_CHANGE_RE.search(beat_txt))
            if is_fb or has_wardrobe_change:
                scene_char_sleeve_state.clear()
                continue
            cast_ids = [str(c) for c in (pnl.get("character_ids") or []) if c]
            if not prompt_txt or not cast_ids:
                continue

            prompt_sleeve = classify_prompt_sleeve_regime(prompt_txt)
            for cid in cast_ids:
                cobj = char_by_id.get(cid)
                cname = _strip_parenthetical(str((cobj or {}).get("name") or cid))
                tmpl_lock = char_sleeve_locks.get(cid) or {}
                tmpl_sleeve = str(tmpl_lock.get("sleeve_length") or "unspecified")
                # Prefer character-scoped sleeve mention in multi-character prompts when available;
                # fall back to panel-wide sleeve cue for single-character panels.
                char_prompt_sleeve = classify_character_sleeve_in_prompt(prompt_txt, cobj) if cobj else ""
                eff_panel_sleeve = char_prompt_sleeve or (prompt_sleeve if len(cast_ids) == 1 else "")
                if not eff_panel_sleeve:
                    continue

                if tmpl_sleeve != "unspecified" and eff_panel_sleeve != tmpl_sleeve:
                    issues.append(
                        {
                            "id": f"wardrobe_sleeve_drift_tpl_{pid}_{cid}",
                            "code": "SAME_SCENE_WARDROBE_SLEEVE_DRIFT",
                            "severity": "high",
                            "status": "warn",
                            "category": "continuity",
                            "page": pg_num,
                            "panel_id": pid,
                            "character_id": cid,
                            "title": f"服装袖长偏离角色设定（{pid} · {cname}）",
                            "detail": (
                                f"第 {pg_num} 页 {pid} 中「{cname}」的提示词出现了「{_SLEEVE_LABEL_ZH.get(eff_panel_sleeve, eff_panel_sleeve)}」，"
                                f"与角色设定集锁定的「{_SLEEVE_LABEL_ZH.get(tmpl_sleeve, tmpl_sleeve)}」冲突，易导致同场戏袖子忽长忽短或误遮标志性手臂/关节。"
                            ),
                            "suggestion": (
                                f"在 {pid} 提示词中锁定「{tmpl_lock.get('canonical_phrase') or tmpl_sleeve}」，"
                                f"并在负向词加入：{tmpl_lock.get('forbidden_negative') or 'mismatched sleeve length'}。"
                            ),
                            "target_step": "prompts",
                            "target_id": pid,
                        }
                    )

                if loc_id:
                    skey = (loc_id, cid)
                    prev_rec = scene_char_sleeve_state.get(skey)
                    if prev_rec is not None:
                        prev_sl, prev_pid = prev_rec
                        if prev_sl and prev_sl != eff_panel_sleeve:
                            issues.append(
                                {
                                    "id": f"wardrobe_sleeve_drift_scene_{pid}_{cid}",
                                    "code": "SAME_SCENE_WARDROBE_SLEEVE_DRIFT",
                                    "severity": "high",
                                    "status": "warn",
                                    "category": "continuity",
                                    "page": pg_num,
                                    "panel_id": pid,
                                    "character_id": cid,
                                    "title": f"同场景跨格袖长跳变（{prev_pid} → {pid} · {cname}）",
                                    "detail": (
                                        f"同一连续场景 `{loc_id}` 中，「{cname}」在 {prev_pid} 为「{_SLEEVE_LABEL_ZH.get(prev_sl, prev_sl)}」，"
                                        f"但在紧邻的 {pid} 突变为「{_SLEEVE_LABEL_ZH.get(eff_panel_sleeve, eff_panel_sleeve)}」（无换衣或跨日剧情），造成明显的服装连贯性穿帮。"
                                    ),
                                    "suggestion": (
                                        f"统一同场景 {prev_pid} 与 {pid} 的「{cname}」袖长锚点（保持与前格及角色三视图一致），"
                                        f"并补充手臂自然分离描述防止袖口与肢体粘连。"
                                    ),
                                    "target_step": "prompts",
                                    "target_id": pid,
                                }
                            )
                    scene_char_sleeve_state[skey] = (eff_panel_sleeve, pid)

    return {
        "ok": len(issues) == 0,
        "issues_count": len(issues),
        "issues": issues,
        "character_design_warnings": audit_characters_drift_risk(
            list(
                (manifest_or_dict.get("characters") if isinstance(manifest_or_dict, dict) else getattr(manifest_or_dict, "characters", []))
                or []
            )
        ),
    }


# ============================================================================
# 6B. Same-Scene Wardrobe / Sleeve-Length Lock Helpers
# ============================================================================

_SLEEVE_NEG_PREFIX_RE = re.compile(
    r"(?:^|[\s,，;；(（/、]|完全|绝对|严禁|严格)(?:无|没有|非|不是|不要|不带|不含|禁止|避免|切忌|no|not|never|zero|without|avoid|forbid|strictly\s+no)\s*$",
    re.I,
)

_SLEEVE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "short_sleeved",
        re.compile(
            r"短袖|半袖|泡泡短袖|五分袖|短款泡泡袖|short[\s-]*sleev\w*|puff(?:ed)?\s+short\s+sleev\w*|cap\s+sleev\w*|half[\s-]*sleev\w*",
            re.I,
        ),
    ),
    (
        "long_sleeved",
        re.compile(
            r"长袖|长款袖|衬衫长袖|外套长袖|针织长袖|水手长袖|long[\s-]*sleev\w*|full[\s-]*length\s+sleev\w*|wrist[\s-]*length\s+sleev\w*",
            re.I,
        ),
    ),
    (
        "sleeveless",
        re.compile(
            r"无袖|吊带|背心|抹胸|挂脖|露肩无袖|sleeveless|tank\s+top|spaghetti\s+strap\w*|halter\s+top|camisole",
            re.I,
        ),
    ),
]

_WARDROBE_CHANGE_RE = re.compile(
    r"换衣|换上|换了|脱下外套|穿上外套|披上外套|换装|次日|第二天|翌晨|几天后|数日后|多年后|五十年后|"
    r"changed\s+(?:clothes|outfit|into)|put\s+on\s+a\s+(?:coat|jacket)|took\s+off\s+(?:coat|jacket)|next\s+morning|days?\s+later|years?\s+later",
    re.I,
)

_SLEEVE_LABEL_ZH: dict[str, str] = {
    "short_sleeved": "短袖 (short-sleeved)",
    "long_sleeved": "长袖 (long-sleeved)",
    "sleeveless": "无袖 (sleeveless)",
    "unspecified": "未指定袖长",
}

_SLEEVE_LOCK_META: dict[str, dict[str, Any]] = {
    "short_sleeved": {
        "canonical_phrase": "short-sleeved top/dress leaving bare forearms cleanly visible below the elbows",
        "forbidden_negative": "long-sleeved, full-length sleeves, sleeves covering forearms, wrist cuffs, sleeveless bare shoulders, tank top",
        "forbidden_drifts": [
            "long sleeves covering forearms/wrists or sleeveless bare shoulders (must stay strictly short-sleeved matching ref & same-scene panels)"
        ],
    },
    "long_sleeved": {
        "canonical_phrase": "long-sleeved garment neatly covering both arms down to the wrists",
        "forbidden_negative": "short-sleeved, sleeveless, bare forearms, bare shoulders, tank top, cap sleeves",
        "forbidden_drifts": [
            "short sleeves or sleeveless bare arms (must stay strictly long-sleeved matching ref & same-scene panels)"
        ],
    },
    "sleeveless": {
        "canonical_phrase": "sleeveless garment leaving both shoulders and full arms cleanly bare",
        "forbidden_negative": "long-sleeved, short-sleeved, puffy sleeves, arm cuffs, jacket sleeves",
        "forbidden_drifts": [
            "added short sleeves or long sleeves (must stay strictly sleeveless matching ref & same-scene panels)"
        ],
    },
    "unspecified": {
        "canonical_phrase": "",
        "forbidden_negative": "",
        "forbidden_drifts": [],
    },
}


def _sleeve_match_is_negated(text: str, start_idx: int) -> bool:
    prefix = text[max(0, start_idx - 24) : start_idx]
    return bool(_SLEEVE_NEG_PREFIX_RE.search(prefix))


def classify_prompt_sleeve_regime(text: str) -> str:
    """Classify the explicit sleeve regime (`short_sleeved` | `long_sleeved` | `sleeveless` | `""`) in text, respecting negations."""
    raw = str(text or "")
    if not raw.strip():
        return ""
    best_pos: int | None = None
    best_regime = ""
    for regime, pat in _SLEEVE_PATTERNS:
        for m in pat.finditer(raw):
            if _sleeve_match_is_negated(raw, m.start()):
                continue
            if best_pos is None or m.start() < best_pos:
                best_pos = m.start()
                best_regime = regime
            break
    return best_regime


def classify_character_sleeve_in_prompt(prompt_text: str, character: Any) -> str:
    """Extract the sleeve regime described specifically near a character's name/alias inside a multi-character prompt."""
    raw = str(prompt_text or "")
    if not raw.strip() or character is None:
        return ""
    lex = build_character_lexicon([character])
    if not lex:
        return ""
    entry = lex[0]
    tokens = [t for t in [*entry.match_tokens, *entry.english_tokens] if len(t) >= 2]
    low = raw.lower()
    for tok in tokens:
        t_low = tok.lower()
        idx = low.find(t_low)
        while idx != -1:
            # Inspect a local window around the character mention (stop at sentence/clause boundaries if far)
            w_start = max(0, idx - 32)
            w_end = min(len(raw), idx + len(tok) + 120)
            window = raw[w_start:w_end]
            reg = classify_prompt_sleeve_regime(window)
            if reg:
                return reg
            idx = low.find(t_low, idx + len(t_low))
    return ""


def extract_character_sleeve_lock(character: Any) -> dict[str, Any]:
    """Extract canonical sleeve-length lock & exposed-arm cues from a character bible/template."""
    c = _normalize_char_dict(character)
    cid = str(c.get("id") or "").strip()
    cname = str(c.get("name") or cid).strip()
    slots = c.get("slots") if isinstance(c.get("slots"), dict) else {}
    upper = str(slots.get("upper") or "")
    anchor = str(slots.get("signature_anchor") or "")
    palette = str(slots.get("canonical_palette") or "")
    notes = str(c.get("consistency_notes") or "")

    # Check upper garment first (highest authority), then signature_anchor / palette / notes
    sleeve_length = "unspecified"
    matched_source = ""
    for field_name, field_txt in (
        ("slots.upper", upper),
        ("slots.signature_anchor", anchor),
        ("slots.canonical_palette", palette),
        ("consistency_notes", notes),
    ):
        reg = classify_prompt_sleeve_regime(field_txt)
        if reg:
            sleeve_length = reg
            matched_source = field_name
            break

    all_txt = f"{upper} {anchor} {palette} {notes}"
    has_exposed_joints = bool(
        re.search(r"机械肘|黄铜.*关节|球形.*关节|bare\s+forearms|exposed\s+(?:brass\s+)?elbow|brass\s+elbow\s+hinge", all_txt, re.I)
    )
    meta = _SLEEVE_LOCK_META.get(sleeve_length, _SLEEVE_LOCK_META["unspecified"])
    return {
        "char_id": cid,
        "name": cname,
        "sleeve_length": sleeve_length,
        "label_zh": _SLEEVE_LABEL_ZH.get(sleeve_length, "未指定袖长"),
        "matched_source": matched_source,
        "canonical_phrase": str(meta["canonical_phrase"]),
        "forbidden_negative": str(meta["forbidden_negative"]),
        "forbidden_drifts": list(meta["forbidden_drifts"]),
        "has_exposed_joints": has_exposed_joints,
        "upper_cue": upper[:160],
    }


def build_wardrobe_sleeve_lock_clause(
    characters: list[Any],
    *,
    scene_sleeve_overrides: dict[str, str] | None = None,
) -> str:
    """Build a crisp prompt lock clause pinning exact sleeve lengths & clean arm anatomy across same-scene panels."""
    overrides = scene_sleeve_overrides if isinstance(scene_sleeve_overrides, dict) else {}
    clauses: list[str] = []
    for ch in characters or []:
        lock = extract_character_sleeve_lock(ch)
        cid = lock["char_id"]
        cname = _strip_parenthetical(lock["name"] or cid)
        sl = str(overrides.get(cid) or lock["sleeve_length"] or "unspecified")
        if sl == "unspecified":
            continue
        meta = _SLEEVE_LOCK_META.get(sl, _SLEEVE_LOCK_META["unspecified"])
        phrase = str(meta["canonical_phrase"])
        if cname and phrase:
            clauses.append(f"{cname}: strictly {phrase}")
    if not clauses:
        return ""
    return (
        f" Same-scene wardrobe sleeve lock: {'; '.join(clauses)}. "
        "Keep both left and right arms anatomically distinct from shoulder to elbow to wrist with zero tangled or fused limbs."
    )


# ============================================================================
# 7. Anti-Micro-Drift Character Design Linter (抗漂移人设体检)
# ============================================================================

_NEGATED_FEATURE_PREFIX_RE = re.compile(
    r"(?:^|[\s,，;；(（/、]|洁净|光滑|素净|完全|彻底|纯)(?:无|没有|去掉|移除|去除|取消|禁止|避免|不要|不带|不含|零|no|zero|without|avoid|remove|clean\s+of)\s*$",
    re.I,
)

_MICRO_DRIFT_RULES: list[dict[str, Any]] = [
    {
        "code": "MICRO_DRIFT_NECK_SEAM_LED",
        "severity": "medium",
        "title": "颈部微细接缝 / 微型指示灯（高漂移风险）",
        "pattern": re.compile(
            r"颈窝[^，。；;\n]{0,12}(?:接缝|指示灯|微光灯|微灯)|颈部[^，。；;\n]{0,10}(?:细缝|接缝|微光|指示灯)|"
            r"咽喉[^，。；;\n]{0,10}(?:指示灯|微光|接缝|微点)|喉部[^，。；;\n]{0,8}(?:接缝|指示灯)|"
            r"neck\s+(?:seam|slit|panel\s+line|led|indicator)|throat\s+(?:seam|led|dot|indicator)",
            re.I,
        ),
        "reason": "常规分格中角色颈宽仅约 40–90px（3–5 个 VAE 潜空间 Token），极易漂移为纯黑机械高领、粗竖条或双线 V 纹。",
        "suggestion": "建议将常驻人设颈部改为干净素净皮肤，由大块面结构特征（如耳部圆形接口、机械肘/腕关节）承担机器人辨识度；若剧情需要，仅在检修特写格临时呈现内部接口。",
    },
    {
        "code": "MICRO_DRIFT_FACIAL_MOLE_MARK",
        "severity": "medium",
        "title": "眼角泪痣 / 微型面部痣点或印记（高漂移风险）",
        "pattern": re.compile(
            r"泪痣|眼角[^，。；;\n]{0,6}(?:小痣|痣)|脸颊[^，。；;\n]{0,6}(?:小痣|微疤)|眉心[^，。；;\n]{0,6}(?:小印|朱砂点)|"
            r"tear\s+mole|beauty\s+mark\s+under\s+eye|tiny\s+(?:facial|cheek)\s+(?:mole|scar)",
            re.I,
        ),
        "reason": "小于 8px 的面部点状标记在多角度与中远景分格中极易忽隐忽现、左右眼互换或被渲染成脏点。",
        "suggestion": "建议取消面部微痣设定，改用稳定的大块面特征（发型分缝、挑染、眉型、眼镜或服装领型）区分角色。",
    },
    {
        "code": "MICRO_DRIFT_TINY_ASYMMETRIC_JEWELRY",
        "severity": "low",
        "title": "微小单侧耳钉 / 鼻钉 / 领针（易丢失或左右镜像漂移）",
        "pattern": re.compile(
            r"单侧[^，。；;\n]{0,8}(?:小耳钉|耳钉|耳环)|微小[^，。；;\n]{0,6}(?:耳钉|胸针|领针)|鼻钉|"
            r"tiny\s+asymmetric\s+(?:earring|stud)|micro\s+lapel\s+pin|tiny\s+nose\s+stud",
            re.I,
        ),
        "reason": "单侧极小饰品在翻面构图和半身格中容易丢失、变对称或左右颠倒。",
        "suggestion": "建议改为尺寸更明确的对称配饰，或升级为醒目的大轮廓标志物（如耳罩式接口、宽领结、手表）。",
    },
    {
        "code": "MICRO_DRIFT_MICRO_TATTOO_TEXT",
        "severity": "medium",
        "title": "皮肤微小文字 / 编号 / 条形码纹身（易乱码漂移）",
        "pattern": re.compile(
            r"(?:锁骨|手腕|颈侧|脖颈|手臂)[^，。；;\n]{0,10}(?:编号|条形码|文字纹身|微字|字符)|"
            r"micro\s+tattoo|barcode\s+on\s+(?:neck|wrist)|serial\s+number\s+on\s+skin",
            re.I,
        ),
        "reason": "扩散模型无法在皮肤小区域稳定复现固定数字或条形码，极易变成 AI 伪文字噪点。",
        "suggestion": "建议从常驻人设移除皮肤文字/编号，仅在剧情特写镜头作为独立视觉道具呈现。",
    },
    {
        "code": "MICRO_DRIFT_INTRICATE_FILIGREE",
        "severity": "low",
        "title": "复杂固定微细暗纹 / 皮肤电路细纹（易每格走样）",
        "pattern": re.compile(
            r"(?:皮肤|蒙皮|脸颊|小臂)[^，。；;\n]{0,10}(?:极细电路纹|细密电路|微细拼缝线|有机蒙皮拼缝线|蒙皮细缝)|"
            r"复杂蕾丝暗纹|细密金丝刺绣|intricate\s+lace\s+filigree|fine\s+circuit\s+lines\s+on\s+skin",
            re.I,
        ),
        "reason": "亚像素级固定细纹在不同分辨率与构图下无法保持拓扑一致，容易引发杂线或 AI 塑料精修感。",
        "suggestion": "建议弱化为大块面材质或剪裁特征（如清晰金属关节环、折褶轮廓、双色拼接），保持干净手绘留白。",
    },
]


def _match_is_negated(text: str, start_idx: int) -> bool:
    prefix = text[max(0, start_idx - 18) : start_idx]
    return bool(_NEGATED_FEATURE_PREFIX_RE.search(prefix))


def audit_character_design_drift_risk(character: dict[str, Any] | Any) -> list[dict[str, Any]]:
    """Lint a single character bible entry or template for sub-token micro-details prone to diffusion drift."""
    if not isinstance(character, dict):
        character = {
            "id": getattr(character, "id", ""),
            "name": getattr(character, "name", ""),
            "slots": getattr(character, "slots", {}) or {},
            "consistency_notes": getattr(character, "consistency_notes", ""),
        }
    cid = str(character.get("id") or "").strip()
    cname = str(character.get("name") or cid or "未命名角色").strip()
    slots = character.get("slots") if isinstance(character.get("slots"), dict) else {}
    fields_to_check: list[tuple[str, str]] = [
        ("slots.head", str(slots.get("head") or "")),
        ("slots.upper", str(slots.get("upper") or "")),
        ("slots.lower", str(slots.get("lower") or "")),
        ("slots.signature_anchor", str(slots.get("signature_anchor") or "")),
        ("slots.canonical_palette", str(slots.get("canonical_palette") or "")),
        ("consistency_notes", str(character.get("consistency_notes") or "")),
    ]

    warnings: list[dict[str, Any]] = []
    seen_codes: set[str] = set()
    for rule in _MICRO_DRIFT_RULES:
        code = str(rule["code"])
        if code in seen_codes:
            continue
        pat: re.Pattern[str] = rule["pattern"]
        hit_field = ""
        hit_snippet = ""
        for fname, ftext in fields_to_check:
            if not ftext:
                continue
            for m in pat.finditer(ftext):
                if _match_is_negated(ftext, m.start()):
                    continue
                hit_field = fname
                hit_snippet = m.group(0).strip()
                break
            if hit_snippet:
                break
        if hit_snippet:
            seen_codes.add(code)
            warnings.append(
                {
                    "code": code,
                    "severity": rule["severity"],
                    "character_id": cid,
                    "character_name": cname,
                    "field": hit_field,
                    "matched_text": hit_snippet,
                    "title": f"「{cname}」存在高漂移微细设定：{rule['title']}",
                    "reason": rule["reason"],
                    "suggestion": rule["suggestion"],
                }
            )
    return warnings


def audit_characters_drift_risk(characters: list[Any]) -> list[dict[str, Any]]:
    """Run Anti-Micro-Drift design linting across all characters in a manifest or cast list."""
    out: list[dict[str, Any]] = []
    for ch in characters or []:
        out.extend(audit_character_design_drift_risk(ch))
    return out


_MICRO_DRIFT_CLEAN_REPLACEMENTS: dict[str, tuple[str, str]] = {
    "MICRO_DRIFT_NECK_SEAM_LED": (
        "洁净光滑素净脖颈",
        "改为洁净素净皮肤脖颈，由耳部/关节等大块面特征承担辨识度",
    ),
    "MICRO_DRIFT_FACIAL_MOLE_MARK": (
        "洁净清透面部轮廓",
        "移除微米级面部痣点，改用发型/眼神等稳定大特征",
    ),
    "MICRO_DRIFT_TINY_ASYMMETRIC_JEWELRY": (
        "",
        "移除易丢失的单侧微小耳钉/领针",
    ),
    "MICRO_DRIFT_MICRO_TATTOO_TEXT": (
        "",
        "移除皮肤上的微细编号/条形码文字，避免 AI 乱码噪点",
    ),
    "MICRO_DRIFT_INTRICATE_FILIGREE": (
        "简洁利落的服装剪裁与清晰材质轮廓",
        "简化亚像素级皮肤/蕾丝细纹为大块面清爽剪裁",
    ),
}

_CLAUSE_SEP_RE = re.compile(r"([，,；;。.\n])")


def _clean_text_for_micro_drift(text: str) -> tuple[str, list[str]]:
    """Remove or rewrite micro-drift clauses in one field so re-linting yields 0 warnings."""
    if not text or not text.strip():
        return text, []
    removed_codes: list[str] = []
    # Split preserving punctuation separators so we can drop/replace only offending clauses cleanly
    tokens = _CLAUSE_SEP_RE.split(text)
    rebuilt_parts: list[str] = []
    i = 0
    while i < len(tokens):
        clause = tokens[i]
        sep = tokens[i + 1] if i + 1 < len(tokens) else ""
        i += 2
        if not clause:
            continue
        matched_code = ""
        for rule in _MICRO_DRIFT_RULES:
            pat: re.Pattern[str] = rule["pattern"]
            for m in pat.finditer(clause):
                if not _match_is_negated(clause, m.start()):
                    matched_code = str(rule["code"])
                    break
            if matched_code:
                break
        if matched_code:
            if matched_code not in removed_codes:
                removed_codes.append(matched_code)
            repl, _preview = _MICRO_DRIFT_CLEAN_REPLACEMENTS.get(matched_code, ("", ""))
            if repl:
                rebuilt_parts.append(repl + (sep or "，"))
        else:
            rebuilt_parts.append(clause + sep)

    cleaned = "".join(rebuilt_parts)
    cleaned = re.sub(r"[，,；;]{2,}", "，", cleaned)
    cleaned = re.sub(r"^[，,；;、\s]+", "", cleaned)
    cleaned = re.sub(r"[，,；;、\s]+$", "", cleaned)
    return cleaned.strip(), removed_codes


def lint_and_suggest_drift_clean(characters: list[Any]) -> dict[str, Any]:
    """Lint character(s) for sub-token micro-drift risks AND generate 1-click auto-clean character suggestions."""
    import copy

    raw_chars: list[dict[str, Any]] = []
    for ch in characters or []:
        if isinstance(ch, dict):
            raw_chars.append(copy.deepcopy(ch))
        elif hasattr(ch, "model_dump"):
            raw_chars.append(ch.model_dump(mode="json"))
        else:
            raw_chars.append(
                {
                    "id": str(getattr(ch, "id", "") or ""),
                    "name": str(getattr(ch, "name", "") or ""),
                    "slots": dict(getattr(ch, "slots", {}) or {}),
                    "consistency_notes": str(getattr(ch, "consistency_notes", "") or ""),
                }
            )

    warnings = audit_characters_drift_risk(raw_chars)
    for w in warnings:
        code = str(w.get("code") or "")
        _repl, preview = _MICRO_DRIFT_CLEAN_REPLACEMENTS.get(code, ("", "简化为稳定的大块面结构设定"))
        w["auto_clean_preview"] = f"将「{w.get('matched_text', '')}」{preview}"

    cleaned_characters: list[dict[str, Any]] = []
    changes: list[dict[str, Any]] = []

    for ch in raw_chars:
        cleaned_ch = copy.deepcopy(ch)
        cid = str(cleaned_ch.get("id") or "")
        cname = str(cleaned_ch.get("name") or cid or "未命名角色")
        slots = cleaned_ch.get("slots")
        if isinstance(slots, dict):
            for sk in ("head", "upper", "lower", "signature_anchor", "canonical_palette"):
                orig_val = str(slots.get(sk) or "")
                if not orig_val:
                    continue
                new_val, removed = _clean_text_for_micro_drift(orig_val)
                if removed and new_val != orig_val:
                    slots[sk] = new_val
                    changes.append(
                        {
                            "character_id": cid,
                            "character_name": cname,
                            "field": f"slots.{sk}",
                            "before": orig_val,
                            "after": new_val,
                            "removed_codes": removed,
                        }
                    )
        cnotes = str(cleaned_ch.get("consistency_notes") or "")
        if cnotes:
            new_notes, removed_n = _clean_text_for_micro_drift(cnotes)
            if removed_n and new_notes != cnotes:
                cleaned_ch["consistency_notes"] = new_notes
                changes.append(
                    {
                        "character_id": cid,
                        "character_name": cname,
                        "field": "consistency_notes",
                        "before": cnotes,
                        "after": new_notes,
                        "removed_codes": removed_n,
                    }
                )
        cleaned_characters.append(cleaned_ch)

    sev_list = [str(w.get("severity") or "low") for w in warnings]
    if not warnings:
        risk_level = "clean"
        summary = "抗漂移人设体检通过：所有角色外观特征均处于稳定大块面解析区，跨格漂移风险极低。"
    else:
        if "high" in sev_list or len(warnings) >= 3:
            risk_level = "high"
        elif "medium" in sev_list:
            risk_level = "medium"
        else:
            risk_level = "low"
        summary = (
            f"检测到 {len(warnings)} 处高漂移微细人设特征（如颈缝、微痣或皮肤微字），"
            "AI 在多格中容易画歪或忽隐忽现；可点击「一键优化为抗漂移设定」自动清理。"
        )

    return {
        "ok": len(warnings) == 0,
        "warnings_count": len(warnings),
        "risk_level": risk_level,
        "summary": summary,
        "warnings": warnings,
        "cleaned_characters": cleaned_characters,
        "changes": changes,
        "applied": False,
    }
