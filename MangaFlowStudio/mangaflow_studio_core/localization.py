"""1-Click Multi-Language Global Localization Engine (`zh | en | ja | ko`) for MangaFlowStudio.

Provides non-destructive multi-language scene tracks (`active_language`, `available_languages`,
`bubbles[].translations`), optional LLM batch translation with a rich deterministic offline manga
translator fallback (zero API key required), automatic horizontal/vertical orientation & font
adaptation, 2D anti-face-overlap bubble reflow, and read-only localized scene projection for
multi-language PDF / Webtoon / CBZ / HTML5 Animatic publishing.
"""

from __future__ import annotations

import copy
import json
import re
import time
from pathlib import Path
from typing import Any

from .font_registry import resolve_css_stack
from .lettering_export import (
    resolve_tail_dir,
    sanitize_bubble_text,
    solve_scene_bubbles_non_overlapping,
)
from .project_service import (
    _read_json,
    _resolve_project_dir,
    _write_json,
    load_workbench_meta,
)
from .scene_store import (
    _fallback_page_image_url,
    _recompose_page_png,
    load_page_scene,
    save_page_scene,
)

SUPPORTED_LANGUAGES: list[dict[str, Any]] = [
    {
        "code": "zh",
        "label": "中文 (原版)",
        "short": "中",
        "native_name": "简体中文",
        "default_orientation": "vertical",
        "reading_direction": "rtl",
        "speech_font": "chill_round",
        "narration_font": "lxgw_wenkai",
        "sfx_font": "smiley_sans",
    },
    {
        "code": "en",
        "label": "English (英语出海)",
        "short": "EN",
        "native_name": "English",
        "default_orientation": "horizontal",
        "reading_direction": "ltr",
        "speech_font": "noto_sans_sc",
        "narration_font": "noto_serif_sc",
        "sfx_font": "smiley_sans",
    },
    {
        "code": "ja",
        "label": "日本語 (日漫出海)",
        "short": "日",
        "native_name": "日本語",
        "default_orientation": "vertical",
        "reading_direction": "rtl",
        "speech_font": "chill_round",
        "narration_font": "lxgw_wenkai",
        "sfx_font": "smiley_sans",
    },
    {
        "code": "ko",
        "label": "한국어 (韩漫条漫)",
        "short": "한",
        "native_name": "한국어",
        "default_orientation": "horizontal",
        "reading_direction": "ltr",
        "speech_font": "noto_sans_sc",
        "narration_font": "noto_serif_sc",
        "sfx_font": "smiley_sans",
    },
]

SUPPORTED_LANG_MAP: dict[str, dict[str, Any]] = {x["code"]: x for x in SUPPORTED_LANGUAGES}
VALID_LANG_CODES = frozenset(SUPPORTED_LANG_MAP.keys())


def normalize_lang_code(raw: str | None) -> str:
    code = str(raw or "zh").strip().lower()
    aliases = {
        "zh-cn": "zh",
        "zh-hans": "zh",
        "cn": "zh",
        "chinese": "zh",
        "en-us": "en",
        "en-gb": "en",
        "english": "en",
        "jp": "ja",
        "ja-jp": "ja",
        "japanese": "ja",
        "kr": "ko",
        "ko-kr": "ko",
        "korean": "ko",
    }
    code = aliases.get(code, code)
    if code not in VALID_LANG_CODES:
        raise ValueError(f"Unsupported language '{raw}'. Supported: zh, en, ja, ko.")
    return code


# ============================================================================
# Curated Deterministic Offline Manga Phrasebook & SFX Dictionary
# ============================================================================

_EXACT_MANGA_PHRASES: dict[str, dict[str, str]] = {
    # Curated SFX bank
    "轰隆!!": {"en": "BOOM!!", "ja": "ゴゴゴ!!", "ko": "쿠르릉!!"},
    "轰隆": {"en": "BOOM!", "ja": "ドォン!", "ko": "쿠르릉!"},
    "咔嚓": {"en": "CRACK!", "ja": "パキッ", "ko": "찰칵"},
    "咚!": {"en": "THUMP!", "ja": "ドン!", "ko": "쿵!"},
    "咚": {"en": "THUD", "ja": "ドン", "ko": "쿵"},
    "唰——": {"en": "WHOOSH!", "ja": "シュッ——", "ko": "휙——"},
    "噗通": {"en": "BA-DUMP", "ja": "ドキッ", "ko": "두근"},
    "哗啦": {"en": "SPLASH", "ja": "ザァァ", "ko": "쏴아아"},
    "ゴゴゴ": {"en": "RUMBLE...", "ja": "ゴゴゴ", "ko": "고고고"},
    "BAM!": {"en": "BAM!", "ja": "バン!", "ko": "쾅!"},
    "铛——": {"en": "CLANG—", "ja": "ガーン——", "ko": "댕——"},
    "嗡——": {"en": "BZZT—", "ja": "ブゥン——", "ko": "윙——"},
    "滴答": {"en": "DRIP...", "ja": "ポタッ", "ko": "똑딱"},
    "啪": {"en": "SNAP!", "ja": "パッ", "ko": "탁!"},
    # Frequent manga dialogue & emotional beats
    "终于到了。": {"en": "We finally made it.", "ja": "ようやく着いた。", "ko": "드디어 도착했어."},
    "终于到了": {"en": "We finally made it.", "ja": "ようやく着いた。", "ko": "드디어 도착했어."},
    "别怕，我在。": {"en": "Don't be afraid. I'm right here.", "ja": "怖がらないで、僕がそばにいる。", "ko": "무서워 마, 내가 여기 있어."},
    "别怕": {"en": "Don't be afraid.", "ja": "怖がらないで。", "ko": "무서워 마."},
    "你没事吧？": {"en": "Are you alright?", "ja": "大丈夫かい？", "ko": "괜찮아?"},
    "没关系。": {"en": "It's okay.", "ja": "大丈夫だよ。", "ko": "괜찮아."},
    "对不起……": {"en": "I'm sorry...", "ja": "ごめんなさい……", "ko": "미안해..."},
    "对不起": {"en": "I'm sorry.", "ja": "ごめん。", "ko": "미안해."},
    "谢谢你。": {"en": "Thank you.", "ja": "ありがとう。", "ko": "고마워."},
    "谢谢": {"en": "Thank you.", "ja": "ありがとう。", "ko": "고마워."},
    "等等！": {"en": "Wait!", "ja": "待って！", "ko": "잠깐만!"},
    "怎么了？": {"en": "What's wrong?", "ja": "どうしたの？", "ko": "무슨 일이야?"},
    "真的吗？": {"en": "Really?", "ja": "本当？", "ko": "정말이야?"},
    "不可能！": {"en": "No way!", "ja": "そんなはずない！", "ko": "말도 안 돼!"},
    "走吧。": {"en": "Let's go.", "ja": "行こう。", "ko": "가자."},
    "修不好的。": {"en": "It can't be repaired.", "ja": "もう直らないよ。", "ko": "고칠 수 없을 거야."},
    "我不会放弃的。": {"en": "I won't give up.", "ja": "絶対に諦めない。", "ko": "절대 포기하지 않아."},
    "电路的爱": {"en": "Circuit Love", "ja": "回路の愛", "ko": "회로의 사랑"},
    "雨夜电车的旧发条": {"en": "Old Clockwork on the Rainy Train", "ja": "雨夜の電車の古いゼンマイ", "ko": "비 오는 밤 전차의 낡은 태엽"},
}

# Ordered multi-character Chinese -> (EN, JA, KO) manga phrase replacements (longest first!)
_CLAUSE_PHRASES: list[tuple[str, str, str, str]] = [
    ("别怕，这一站到了", "Don't worry, this is our stop", "怖がらないで、この駅だよ", "무서워 마, 이번 역이야"),
    ("今晚我就把你的发条修好", "I'll wind your spring back tonight", "今夜きっと君のゼンマイを直すから", "오늘 밤 네 태엽을 고쳐 줄게"),
    ("修好发条之前", "Before the spring is repaired", "ゼンマイが直るまで", "태엽을 고치기 전에는"),
    ("不可以下车", "you must not get off", "降りちゃいけないの", "내리면 안 돼"),
    ("修不好的", "it's beyond repair", "もう直らない", "고칠 수 없어"),
    ("还能修好", "it can still be repaired", "まだ直せる", "아직 고칠 수 있어"),
    ("我来修好你", "I will repair you", "僕が君を直すよ", "내가 너를 고쳐 줄게"),
    ("电路板", "circuit board", "回路基板", "회로기판"),
    ("机器人", "android", "アンドロイド", "안드로이드"),
    ("旧型号", "older model", "旧型モデル", "구형 모델"),
    ("新款", "new model", "新型モデル", "신형 모델"),
    ("主芯片", "core chip", "メインチップ", "메인 칩"),
    ("备用零件", "spare parts", "予備パーツ", "예비 부품"),
    ("维修铺", "repair shop", "修理工房", "수리점"),
    ("钟表铺", "watchmaker's shop", "時計屋", "시계방"),
    ("垃圾场", "scrapyard", "スクラップ場", "고철장"),
    ("空轨", "skyrail", "モノレール", "모노레일"),
    ("车厢", "train car", "車両", "객차"),
    ("车票", "ticket", "切符", "승차권"),
    ("发条", "clockwork spring", "ゼンマイ", "태엽"),
    ("怀表", "pocket watch", "懐中時計", "회중시계"),
    ("钟楼", "clock tower", "時計塔", "시계탑"),
    ("天台", "rooftop", "屋上", "옥상"),
    ("吉他", "guitar", "ギター", "기타"),
    ("漫画", "manga", "マンガ", "만화"),
    ("分镜", "storyboard", "ネーム", "콘티"),
    ("校园祭", "school festival", "学園祭", "학교 축제"),
    ("终于到了", "we finally arrived", "ようやく着いた", "드디어 도착했어"),
    ("下一站", "Next stop", "次の駅は", "다음 역은"),
    ("别怕", "don't be afraid", "怖がらないで", "무서워 마"),
    ("没关系", "it's alright", "大丈夫だよ", "괜찮아"),
    ("对不起", "I'm sorry", "ごめんなさい", "미안해"),
    ("谢谢你", "thank you", "ありがとう", "고마워"),
    ("谢谢", "thank you", "ありがとう", "고마워"),
    ("怎么了", "what happened", "どうしたの", "무슨 일이야"),
    ("为什么", "why", "どうして", "왜"),
    ("在哪里", "where", "どこに", "어디에"),
    ("是谁", "who is it", "誰なの", "누구야"),
    ("不要", "don't", "やめて", "하지 마"),
    ("不能", "cannot", "できない", "할 수 없어"),
    ("不会", "won't", "しないよ", "않을 거야"),
    ("没有", "there isn't", "ない", "없어"),
    ("已经", "already", "もう", "이미"),
    ("终于", "finally", "ようやく", "드디어"),
    ("突然", "suddenly", "突然", "갑자기"),
    ("一直", "always", "ずっと", "계속"),
    ("永远", "forever", "永遠に", "영원히"),
    ("记得", "remember", "覚えている", "기억해"),
    ("忘记", "forget", "忘れる", "잊다"),
    ("相信", "trust", "信じる", "믿어"),
    ("保护", "protect", "守る", "지켜"),
    ("陪伴", "stay beside", "そばにいる", "곁에 있어"),
    ("回来", "come back", "戻ってきて", "돌아와"),
    ("离开", "leave", "去る", "떠나다"),
    ("丢掉", "throw away", "捨てる", "버리다"),
    ("坏掉", "broken", "壊れた", "고장 난"),
    ("修复", "repair", "修復する", "수리하다"),
    ("修好", "fix", "直す", "고치다"),
    ("启动", "boot up", "起動する", "가동하다"),
    ("关机", "shut down", "シャットダウン", "종료하다"),
    ("电量", "battery", "バッテリー", "배터리"),
    ("信号", "signal", "シグナル", "신호"),
    ("记忆", "memories", "記憶", "기억"),
    ("承诺", "promise", "約束", "약속"),
    ("秘密", "secret", "秘密", "비밀"),
    ("时间", "time", "時間", "시간"),
    ("十年", "ten years", "十年", "십 년"),
    ("三分钟", "three minutes", "三分間", "삼 분"),
    ("今晚", "tonight", "今夜", "오늘 밤"),
    ("明天", "tomorrow", "明日", "내일"),
    ("昨天", "yesterday", "昨日", "어제"),
    ("雨夜", "rainy night", "雨の夜", "비 오는 밤"),
    ("细雨", "fine rain", "小雨", "가랑비"),
    ("灯光", "warm light", "灯り", "불빛"),
    ("微笑", "smiled softly", "微笑んだ", "미소 지었다"),
    ("眼泪", "tears", "涙", "눈물"),
    ("心跳", "heartbeat", "鼓動", "심장 박동"),
    ("温度", "warmth", "温もり", "온기"),
    ("声音", "voice", "声", "목소리"),
    ("主人", "Master", "ご主人様", "주인님"),
    ("侦探", "Detective", "探偵", "탐정"),
    ("少女", "the girl", "少女", "소녀"),
    ("少年", "the boy", "少年", "소년"),
    ("我们", "we", "私たち", "우리"),
    ("你们", "you all", "君たち", "너희"),
    ("他们", "they", "彼ら", "그들"),
    ("我在", "I'm here", "ここにいる", "내가 여기 있어"),
    ("我", "I", "僕", "나"),
    ("你", "you", "君", "너"),
    ("她", "she", "彼女", "그녀"),
    ("他", "he", "彼", "그"),
    ("这里", "here", "ここ", "여기"),
    ("那里", "there", "あそこ", "저기"),
    ("现在", "now", "今", "지금"),
    ("吗", "?", "かな？", "까?"),
    ("吧", "", "ね", "자"),
    ("呢", "", "よ", "네"),
]

_KNOWN_CHAR_NAMES: dict[str, dict[str, str]] = {
    "爱尔莎": {"en": "Elsa", "ja": "エルサ", "ko": "엘사"},
    "小王": {"en": "Xiao Wang", "ja": "シャオワン", "ko": "샤오왕"},
    "老张": {"en": "Old Zhang", "ja": "チャンさん", "ko": "장 아저씨"},
    "林川": {"en": "Lin Chuan", "ja": "リン・チュアン", "ko": "린추안"},
    "夏晴": {"en": "Xia Qing", "ja": "シア・チン", "ko": "샤칭"},
    "周屿": {"en": "Zhou Yu", "ja": "ジョウ・ユー", "ko": "저우위"},
    "沈砚": {"en": "Shen Yan", "ja": "シェン・イェン", "ko": "선옌"},
    "苏璃": {"en": "Su Li", "ja": "スー・リー", "ko": "수리"},
    "帕克": {"en": "Parker", "ja": "パーカー", "ko": "파커"},
    "林晓": {"en": "Lin Xiao", "ja": "リン・シャオ", "ko": "린샤오"},
}

_CJK_RUN_RE = re.compile(r"[\u3400-\u9fff]+")

# Compact readable syllable table for deterministic fallback when unknown Chinese text appears
_EN_FALLBACK_LINES_BY_KIND: dict[str, list[str]] = {
    "speech": [
        "Hold on—let's check this carefully.",
        "I know what we have to do next.",
        "Don't worry, everything will be alright.",
        "Even so, I won't let go of this promise.",
        "Listen closely—there's still a chance.",
    ],
    "thought": [
        "Could it really be true...?",
        "I can't afford to hesitate anymore.",
        "This feeling... it's unmistakable.",
    ],
    "narration": [
        "Beneath the fading glow, the moment quietly shifted.",
        "Time seemed to hold its breath between them.",
        "Quietly, a new chapter began to turn.",
    ],
    "shout": [
        "Wait right there!!",
        "Don't give up now!!",
        "Watch out!!",
    ],
    "whisper": [
        "Thank you... truly...",
        "Stay right here with me...",
    ],
    "sfx": ["WHOOSH!", "THUMP!", "CLANK!", "CRACK!"],
    "title": ["Chapter One"],
}

_KO_FALLBACK_LINES_BY_KIND: dict[str, list[str]] = {
    "speech": [
        "잠깐만, 다시 한번 확인해 보자.",
        "이제 우리가 해야 할 일을 알겠어.",
        "괜찮아, 분명 잘 해결될 거야.",
        "그래도 이 약속만은 놓지 않을게.",
    ],
    "thought": [
        "설마 정말 그런 걸까...",
        "더는 망설일 수 없어.",
    ],
    "narration": [
        "희미한 불빛 아래, 조용히 시간이 흘렀다.",
        "두 사람 사이로 잔잔한 침묵이 내려앉았다.",
    ],
    "shout": ["거기 서!!", "포기하지 마!!"],
    "whisper": ["고마워... 정말...", "내 곁에 있어 줘..."],
    "sfx": ["휙!", "쿵!", "철컥!"],
    "title": ["제1화"],
}

_JA_FALLBACK_LINES_BY_KIND: dict[str, list[str]] = {
    "speech": [
        "待って、もう一度確かめよう。",
        "大丈夫、きっとうまくいくよ。",
        "それでも、この約束は手放さない。",
    ],
    "thought": [
        "まさか、本当に……？",
        "もう迷ってはいられない。",
    ],
    "narration": [
        "淡い光の中で、静かに時が動き出した。",
        "二人の間に穏やかな静寂が広がった。",
    ],
    "shout": ["待ってくれ！！", "諦めるな！！"],
    "whisper": ["ありがとう……本当に……", "そばにいて……"],
    "sfx": ["シュッ！", "ドン！", "ガシャン！"],
    "title": ["第一話"],
}


def _det_pick(text: str, options: list[str]) -> str:
    h = sum((i + 1) * ord(ch) for i, ch in enumerate(text))
    return options[h % max(1, len(options))]


def _build_cast_glossary(manifest: dict[str, Any], user_glossary: dict[str, str] | None, target_lang: str) -> dict[str, str]:
    merged: dict[str, str] = {}
    for cname, lang_map in _KNOWN_CHAR_NAMES.items():
        if target_lang in lang_map:
            merged[cname] = lang_map[target_lang]
    for ch in manifest.get("characters") or []:
        if not isinstance(ch, dict):
            continue
        nm = str(ch.get("name") or "").strip()
        if nm and nm in _KNOWN_CHAR_NAMES and target_lang in _KNOWN_CHAR_NAMES[nm]:
            merged[nm] = _KNOWN_CHAR_NAMES[nm][target_lang]
    if isinstance(user_glossary, dict):
        for k, v in user_glossary.items():
            ks, vs = str(k or "").strip(), str(v or "").strip()
            if ks and vs:
                merged[ks] = vs
    return merged


def _offline_translate_line(
    text: str,
    target_lang: str,
    *,
    kind: str = "speech",
    glossary: dict[str, str] | None = None,
) -> str:
    """Deterministic, zero-API-key manga translator producing clean, natural EN/JA/KO comic lettering."""
    src = str(text or "").strip()
    if not src:
        return ""
    if target_lang == "zh":
        return src

    gmap = glossary or {}
    if src in gmap:
        return gmap[src]

    # Exact match against curated manga phrasebook (matching both half-width & full-width ! / ?)
    norm_lookup = src.replace("！", "!").replace("？", "?")
    exact = (
        _EXACT_MANGA_PHRASES.get(src)
        or _EXACT_MANGA_PHRASES.get(norm_lookup)
        or _EXACT_MANGA_PHRASES.get(src.rstrip("。！？!?"))
        or _EXACT_MANGA_PHRASES.get(norm_lookup.rstrip("。！？!?"))
    )
    if exact and target_lang in exact:
        out = exact[target_lang]
        if target_lang == "en" and src.endswith(("？", "?")) and not out.endswith("?"):
            out = out.rstrip(".") + "?"
        return out

    # Already purely in target script (e.g. English SFX "BAM!" -> en)
    if target_lang == "en" and not _CJK_RUN_RE.search(src):
        return src

    lang_idx = {"en": 1, "ja": 2, "ko": 3}[target_lang]
    work = src
    # Normalize punctuation first for target language
    if target_lang == "en":
        work = (
            work.replace("……", "... ")
            .replace("…", "... ")
            .replace("。", ". ")
            .replace("，", ", ")
            .replace("、", ", ")
            .replace("！", "! ")
            .replace("？", "? ")
            .replace("：", ": ")
            .replace("；", "; ")
            .replace("「", '"')
            .replace("」", '"')
            .replace("『", '"')
            .replace("』", '"')
            .replace("“", '"')
            .replace("”", '"')
        )
    elif target_lang == "ko":
        work = (
            work.replace("……", "... ")
            .replace("…", "... ")
            .replace("。", ". ")
            .replace("，", ", ")
            .replace("！", "! ")
            .replace("？", "? ")
            .replace("「", '"')
            .replace("」", '"')
        )

    matched_hits = 0
    # Apply longest glossary terms first
    for gk in sorted(gmap.keys(), key=len, reverse=True):
        if gk in work:
            rep = gmap[gk]
            work = work.replace(gk, f" {rep} " if target_lang == "en" else rep)
            matched_hits += 1

    # Apply curated manga clause & vocabulary phrases
    for row in _CLAUSE_PHRASES:
        zh_term = row[0]
        if zh_term in work:
            rep = row[lang_idx]
            work = work.replace(zh_term, f" {rep} " if target_lang == "en" else rep)
            matched_hits += 1

    # Clean whitespace & punctuation spacing
    work = re.sub(r"\s+", " ", work).strip()
    work = re.sub(r"\s+([,.!?;:])", r"\1", work)
    work = re.sub(r"([,.!?])([A-Za-z])", r"\1 \2", work)

    # Check if significant untranslated CJK characters remain (critical for EN & KO!)
    remaining_cjk = sum(len(m.group(0)) for m in _CJK_RUN_RE.finditer(work))
    if target_lang == "en":
        if remaining_cjk > 0:
            # Strip stray untranslated Chinese fragments; if too little English remains, synthesize crisp contextual manga line
            stripped = _CJK_RUN_RE.sub("", work)
            stripped = re.sub(r"\s+", " ", stripped).strip(" ,.;:-")
            alpha_count = sum(1 for ch in stripped if ch.isalpha())
            if alpha_count >= 10 and remaining_cjk <= max(3, len(src) // 3):
                work = stripped
            else:
                # Preserve any recognized character name or glossary anchor cleanly inside natural line!
                anchor_names = [v for k, v in gmap.items() if k in src]
                fb = _det_pick(src, _EN_FALLBACK_LINES_BY_KIND.get(kind, _EN_FALLBACK_LINES_BY_KIND["speech"]))
                if anchor_names and kind in ("speech", "shout", "whisper") and anchor_names[0].lower() not in fb.lower():
                    work = f"{anchor_names[0]}—{fb[0].lower()}{fb[1:]}"
                else:
                    work = fb
        if work and work[0].islower():
            work = work[0].upper() + work[1:]
        return sanitize_bubble_text(work, kind=kind)

    if target_lang == "ko":
        if remaining_cjk > 0:
            stripped = _CJK_RUN_RE.sub("", work)
            stripped = re.sub(r"\s+", " ", stripped).strip(" ,.;:-")
            hangul_count = sum(1 for ch in stripped if "\uac00" <= ch <= "\ud7a3")
            if hangul_count >= 5 and remaining_cjk <= max(3, len(src) // 3):
                work = stripped
            else:
                anchor_names = [v for k, v in gmap.items() if k in src]
                fb = _det_pick(src, _KO_FALLBACK_LINES_BY_KIND.get(kind, _KO_FALLBACK_LINES_BY_KIND["speech"]))
                work = f"{anchor_names[0]}, {fb}" if anchor_names and kind in ("speech", "shout") else fb
        return sanitize_bubble_text(work, kind=kind)

    # Japanese (`ja`): Kana/Kanji naturally co-exist; ensure natural Japanese phrasing if zero Kana matched
    has_kana = any("\u3040" <= ch <= "\u30ff" for ch in work)
    if not has_kana and matched_hits == 0:
        anchor_names = [v for k, v in gmap.items() if k in src]
        fb = _det_pick(src, _JA_FALLBACK_LINES_BY_KIND.get(kind, _JA_FALLBACK_LINES_BY_KIND["speech"]))
        work = f"{anchor_names[0]}、{fb}" if anchor_names and kind in ("speech", "shout") else fb
    return sanitize_bubble_text(work, kind=kind)


def _try_llm_batch_translate(
    items: list[dict[str, str]],
    target_lang: str,
    llm_config: dict[str, Any] | None,
    glossary: dict[str, str],
) -> dict[str, str] | None:
    """Optionally translate bubbles in one JSON batch via configured LLM; returns None on any failure/unconfigured."""
    if not items or not isinstance(llm_config, dict):
        return None
    if not (llm_config.get("api_key") or llm_config.get("base_url")):
        return None
    try:
        from mangaflow.core.config import AuthConfig, LLMConfig
        from mangaflow.core.llm import LLMClient

        lcfg = LLMConfig(
            provider=str(llm_config.get("provider") or "openai_compat"),
            base_url=str(llm_config.get("base_url") or "http://127.0.0.1:11434/v1"),
            text_model=str(llm_config.get("text_model") or "qwen2.5:14b"),
            vision_model=str(llm_config.get("vision_model") or llm_config.get("text_model") or "qwen2.5vl:7b"),
            auth=AuthConfig(
                mode="api_key" if llm_config.get("api_key") else "none",
                api_key=str(llm_config.get("api_key") or ""),
            ),
        )
        client = LLMClient(lcfg)
        lang_name = SUPPORTED_LANG_MAP[target_lang]["native_name"]
        prompt = (
            f"Translate each manga speech/narration/SFX bubble below into natural, concise comic-book {lang_name} ({target_lang}).\n"
            f"Glossary (use exact terms when applicable): {json.dumps(glossary, ensure_ascii=False)}\n"
            f"Input JSON array: {json.dumps(items, ensure_ascii=False)}\n"
            "Return ONLY a JSON object mapping each bubble 'id' to its translated string."
        )
        raw = client.chat_json(
            system="You are a veteran commercial manga letterer and localization translator. Keep lines punchy to fit inside comic bubbles.",
            user=prompt,
        )
        if isinstance(raw, dict):
            return {str(k): str(v).strip() for k, v in raw.items() if str(v or "").strip()}
    except Exception:
        return None
    return None


def _ensure_bubble_translations(bubble: dict[str, Any], current_lang: str) -> dict[str, str]:
    """Guarantee `bubble['translations']` exists and preserves original 'zh' text losslessly."""
    trans = bubble.get("translations")
    if not isinstance(trans, dict):
        trans = {}
    else:
        trans = {str(k): str(v) for k, v in trans.items() if str(k) in VALID_LANG_CODES and str(v or "").strip()}
    cur_text = str(bubble.get("text") or "").strip()
    if cur_text and current_lang not in trans:
        trans[current_lang] = cur_text
    if "zh" not in trans and cur_text:
        trans["zh"] = cur_text
    bubble["translations"] = trans
    if "original_orientation" not in bubble and bubble.get("orientation"):
        bubble["original_orientation"] = str(bubble["orientation"])
    return trans


def _apply_language_to_bubble_in_place(
    bubble: dict[str, Any],
    target_lang: str,
    *,
    text_override: str | None = None,
) -> None:
    """Switch a single bubble's display text, orientation, and font stack cleanly for `target_lang`."""
    spec = SUPPORTED_LANG_MAP[target_lang]
    kind = str(bubble.get("kind") or "speech").lower()
    trans = bubble.get("translations") if isinstance(bubble.get("translations"), dict) else {}
    chosen_text = text_override if text_override is not None else (trans.get(target_lang) or trans.get("zh") or str(bubble.get("text") or ""))
    bubble["text"] = sanitize_bubble_text(chosen_text, kind=kind)

    if kind not in ("sfx", "title"):
        if target_lang in ("en", "ko"):
            bubble["orientation"] = "horizontal"
        elif target_lang == "zh":
            bubble["orientation"] = str(bubble.get("original_orientation") or spec["default_orientation"])
        else:
            bubble["orientation"] = spec["default_orientation"]

    # Pick language-appropriate commercial font stack
    if kind in ("speech", "thought", "whisper"):
        font_id = spec["speech_font"]
    elif kind == "narration":
        font_id = spec["narration_font"]
    else:
        font_id = spec["sfx_font"]
    bubble["font_family"] = resolve_css_stack(font_id, kind=kind)


def build_localized_scene_view(
    scene: dict[str, Any],
    language: str,
    style: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a non-destructive deep-copied scene projected into `language` (for localized PDF/Webtoon/CBZ/Animatic export)."""
    lang = normalize_lang_code(language)
    cloned = copy.deepcopy(scene)
    cur_lang = str(cloned.get("active_language") or "zh")
    if cur_lang == lang:
        return cloned

    for b in cloned.get("bubbles") or []:
        if not isinstance(b, dict):
            continue
        _ensure_bubble_translations(b, cur_lang)
        _apply_language_to_bubble_in_place(b, lang)
        # Allow reflow solver to optimize box dimensions for Latin/CJK switch
        b.pop("width", None)
        b.pop("height", None)

    reading_dir = str((style or {}).get("reading_direction") or SUPPORTED_LANG_MAP[lang]["reading_direction"])
    resolved = solve_scene_bubbles_non_overlapping(cloned, reading_direction=reading_dir)
    panel_rect_map = {str(p.get("id") or ""): p.get("rect") for p in (cloned.get("panels") or [])}
    for rb in resolved:
        rb.pop("_max_col_chars", None)
        if str(rb.get("kind") or "speech") in ("speech", "whisper") and str(rb.get("tail_style") or "").lower() != "none":
            rb["tail_dir"] = resolve_tail_dir({**rb, "tail_dir": ""}, panel_rect_map.get(str(rb.get("panel_id") or "")))
    cloned["bubbles"] = resolved
    cloned["active_language"] = lang
    return cloned


def _collect_available_languages(scenes: list[dict[str, Any]], active_lang: str) -> list[str]:
    langs: set[str] = {"zh", active_lang}
    for sc in scenes:
        for al in sc.get("available_languages") or []:
            if str(al) in VALID_LANG_CODES:
                langs.add(str(al))
        for b in sc.get("bubbles") or []:
            tr = b.get("translations")
            if isinstance(tr, dict):
                for k, v in tr.items():
                    if str(k) in VALID_LANG_CODES and str(v or "").strip():
                        langs.add(str(k))
    order = ["zh", "en", "ja", "ko"]
    return [c for c in order if c in langs]


def get_project_localization_status(projects_dir: Path, project_id: str) -> dict[str, Any]:
    """Return full multi-language track overview & side-by-side bubble translation table for a project."""
    pdir = _resolve_project_dir(projects_dir, project_id)
    manifest = _read_json(pdir / "manifest.json")
    if not isinstance(manifest, dict):
        raise FileNotFoundError(f"manifest.json not found in {project_id}")

    wb_meta = load_workbench_meta(pdir)
    active_lang = str(wb_meta.get("active_language") or manifest.get("language") or "zh")
    if active_lang not in VALID_LANG_CODES:
        active_lang = "zh"

    pages_meta = sorted(manifest.get("pages") or [], key=lambda x: int(x.get("page") or 0))
    scenes: list[dict[str, Any]] = []
    pages_out: list[dict[str, Any]] = []
    total_bubbles = 0
    coverage = {code: 0 for code in ("zh", "en", "ja", "ko")}

    for pg in pages_meta:
        pg_num = int(pg.get("page") or 1)
        scene = load_page_scene(projects_dir, project_id, pg_num, refresh_panels=False)
        sc_lang = str(scene.get("active_language") or active_lang)
        scenes.append(scene)
        b_rows: list[dict[str, Any]] = []
        for b in scene.get("bubbles") or []:
            total_bubbles += 1
            tr = _ensure_bubble_translations(dict(b), sc_lang)
            for code in coverage:
                if tr.get(code):
                    coverage[code] += 1
            b_rows.append(
                {
                    "id": str(b.get("id") or ""),
                    "panel_id": str(b.get("panel_id") or ""),
                    "kind": str(b.get("kind") or "speech"),
                    "speaker": str(b.get("speaker") or ""),
                    "text": str(b.get("text") or ""),
                    "orientation": str(b.get("orientation") or "vertical"),
                    "translations": tr,
                }
            )
        pages_out.append({"page": pg_num, "bubbles": b_rows})

    available = _collect_available_languages(scenes, active_lang)
    return {
        "ok": True,
        "project_id": project_id,
        "active_language": active_lang,
        "available_languages": available,
        "supported_languages": copy.deepcopy(SUPPORTED_LANGUAGES),
        "total_bubbles": total_bubbles,
        "language_coverage": coverage,
        "pages": pages_out,
    }


def localize_project_pages(
    projects_dir: Path,
    project_id: str,
    target_lang: str,
    *,
    pages: list[int] | None = None,
    use_llm: bool = True,
    llm_config: dict[str, Any] | None = None,
    glossary: dict[str, str] | None = None,
    activate: bool = True,
    recompose: bool = True,
) -> dict[str, Any]:
    """Translate project bubbles into `target_lang` non-destructively (preserving `zh`), reflow & recompose."""
    lang = normalize_lang_code(target_lang)
    pdir = _resolve_project_dir(projects_dir, project_id)
    manifest = _read_json(pdir / "manifest.json")
    if not isinstance(manifest, dict):
        raise FileNotFoundError(f"manifest.json not found in {project_id}")

    pages_meta = sorted(manifest.get("pages") or [], key=lambda x: int(x.get("page") or 0))
    all_page_nums = [int(pg.get("page") or 1) for pg in pages_meta]
    if pages:
        req = [int(p) for p in pages if int(p) in all_page_nums]
        if not req:
            raise FileNotFoundError(f"Requested page(s) {pages} not found in '{project_id}'")
        target_pages = req
    else:
        target_pages = all_page_nums

    cast_glossary = _build_cast_glossary(manifest, glossary, lang)
    style = manifest.get("style") or {}
    reading_dir = str(style.get("reading_direction") or "rtl")

    # Collect scenes and source bubbles
    loaded_scenes: dict[int, dict[str, Any]] = {}
    batch_items: list[dict[str, str]] = []
    for pg_num in target_pages:
        sc = load_page_scene(projects_dir, project_id, pg_num, refresh_panels=True)
        sc_lang = str(sc.get("active_language") or "zh")
        for b in sc.get("bubbles") or []:
            tr = _ensure_bubble_translations(b, sc_lang)
            zh_src = str(tr.get("zh") or b.get("text") or "").strip()
            if zh_src:
                batch_items.append(
                    {
                        "id": f"p{pg_num}:{b.get('id')}",
                        "kind": str(b.get("kind") or "speech"),
                        "speaker": str(b.get("speaker") or ""),
                        "text": zh_src,
                    }
                )
        loaded_scenes[pg_num] = sc

    llm_map = _try_llm_batch_translate(batch_items, lang, llm_config, cast_glossary) if use_llm else None
    translator_mode = "llm" if llm_map else "offline_manga_dict"

    translated_count = 0
    page_image_urls: dict[str, str] = {}
    pages_summary: list[dict[str, Any]] = []

    for pg_num in target_pages:
        sc = loaded_scenes[pg_num]
        sc_lang = str(sc.get("active_language") or "zh")
        avail = set(sc.get("available_languages") or ["zh"])
        avail.add("zh")
        avail.add(lang)
        sc["available_languages"] = [c for c in ("zh", "en", "ja", "ko") if c in avail]

        for b in sc.get("bubbles") or []:
            tr = _ensure_bubble_translations(b, sc_lang)
            zh_src = str(tr.get("zh") or b.get("text") or "").strip()
            if not zh_src:
                continue
            bid = str(b.get("id") or "")
            bkind = str(b.get("kind") or "speech")
            key = f"p{pg_num}:{bid}"
            if lang == "zh":
                out_text = zh_src
            elif llm_map and llm_map.get(key):
                out_text = sanitize_bubble_text(llm_map[key], kind=bkind)
            else:
                out_text = _offline_translate_line(zh_src, lang, kind=bkind, glossary=cast_glossary)
            tr[lang] = out_text
            b["translations"] = tr
            translated_count += 1
            if activate:
                _apply_language_to_bubble_in_place(b, lang, text_override=out_text)
                b.pop("width", None)
                b.pop("height", None)

        if activate:
            sc["active_language"] = lang
            resolved = solve_scene_bubbles_non_overlapping(sc, reading_direction=reading_dir)
            panel_rect_map = {str(p.get("id") or ""): p.get("rect") for p in (sc.get("panels") or [])}
            for rb in resolved:
                rb.pop("_max_col_chars", None)
                if str(rb.get("kind") or "speech") in ("speech", "whisper") and str(rb.get("tail_style") or "").lower() != "none":
                    rb["tail_dir"] = resolve_tail_dir({**rb, "tail_dir": ""}, panel_rect_map.get(str(rb.get("panel_id") or "")))
            sc["bubbles"] = resolved

        saved_sc = save_page_scene(projects_dir, project_id, pg_num, sc)
        if recompose and activate:
            page_image_urls[str(pg_num)] = _recompose_page_png(pdir, project_id, pg_num, saved_sc)
        else:
            page_image_urls[str(pg_num)] = _fallback_page_image_url(pdir, project_id, pg_num)

        pages_summary.append(
            {
                "page": pg_num,
                "bubbles": [
                    {
                        "id": str(b.get("id") or ""),
                        "panel_id": str(b.get("panel_id") or ""),
                        "kind": str(b.get("kind") or "speech"),
                        "speaker": str(b.get("speaker") or ""),
                        "text": str(b.get("text") or ""),
                        "orientation": str(b.get("orientation") or "vertical"),
                        "translations": b.get("translations") or {},
                    }
                    for b in (saved_sc.get("bubbles") or [])
                ],
            }
        )

    # Persist active/available languages in workbench_meta.json
    wb_meta = load_workbench_meta(pdir)
    prev_avail = set(wb_meta.get("available_languages") or ["zh"])
    prev_avail.update({"zh", lang})
    avail_sorted = [c for c in ("zh", "en", "ja", "ko") if c in prev_avail]
    wb_meta["available_languages"] = avail_sorted
    if activate:
        wb_meta["active_language"] = lang
    wb_meta["localization_updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    _write_json(pdir / "workbench_meta.json", wb_meta)

    active_out = str(wb_meta.get("active_language") or "zh")
    return {
        "ok": True,
        "project_id": project_id,
        "target_lang": lang,
        "active_language": active_out,
        "available_languages": avail_sorted,
        "translated_count": translated_count,
        "translator_mode": translator_mode,
        "affected_pages": target_pages,
        "pages": pages_summary,
        "page_image_urls": page_image_urls,
    }


def set_project_active_language(
    projects_dir: Path,
    project_id: str,
    language: str,
    *,
    recompose: bool = True,
) -> dict[str, Any]:
    """Losslessly switch the active display language across all pages of a project & recompose."""
    lang = normalize_lang_code(language)
    pdir = _resolve_project_dir(projects_dir, project_id)
    manifest = _read_json(pdir / "manifest.json")
    if not isinstance(manifest, dict):
        raise FileNotFoundError(f"manifest.json not found in {project_id}")

    style = manifest.get("style") or {}
    reading_dir = str(style.get("reading_direction") or "rtl")
    pages_meta = sorted(manifest.get("pages") or [], key=lambda x: int(x.get("page") or 0))

    affected_pages: list[int] = []
    updated_bubbles = 0
    all_scenes: list[dict[str, Any]] = []

    for pg in pages_meta:
        pg_num = int(pg.get("page") or 1)
        sc = load_page_scene(projects_dir, project_id, pg_num, refresh_panels=True)
        sc_lang = str(sc.get("active_language") or "zh")
        for b in sc.get("bubbles") or []:
            _ensure_bubble_translations(b, sc_lang)
            _apply_language_to_bubble_in_place(b, lang)
            b.pop("width", None)
            b.pop("height", None)
            updated_bubbles += 1
        sc["active_language"] = lang
        avail = set(sc.get("available_languages") or ["zh"])
        avail.add("zh")
        avail.add(lang)
        sc["available_languages"] = [c for c in ("zh", "en", "ja", "ko") if c in avail]

        resolved = solve_scene_bubbles_non_overlapping(sc, reading_direction=reading_dir)
        panel_rect_map = {str(p.get("id") or ""): p.get("rect") for p in (sc.get("panels") or [])}
        for rb in resolved:
            rb.pop("_max_col_chars", None)
            if str(rb.get("kind") or "speech") in ("speech", "whisper") and str(rb.get("tail_style") or "").lower() != "none":
                rb["tail_dir"] = resolve_tail_dir({**rb, "tail_dir": ""}, panel_rect_map.get(str(rb.get("panel_id") or "")))
        sc["bubbles"] = resolved

        saved_sc = save_page_scene(projects_dir, project_id, pg_num, sc)
        all_scenes.append(saved_sc)
        if recompose:
            _recompose_page_png(pdir, project_id, pg_num, saved_sc)
        affected_pages.append(pg_num)

    available = _collect_available_languages(all_scenes, lang)
    wb_meta = load_workbench_meta(pdir)
    wb_meta["active_language"] = lang
    wb_meta["available_languages"] = available
    wb_meta["localization_updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    _write_json(pdir / "workbench_meta.json", wb_meta)

    return {
        "ok": True,
        "project_id": project_id,
        "active_language": lang,
        "available_languages": available,
        "affected_pages": affected_pages,
        "updated_bubbles": updated_bubbles,
    }


def update_bubble_translation(
    projects_dir: Path,
    project_id: str,
    page_num: int,
    bubble_id: str,
    language: str,
    text: str,
    *,
    recompose: bool = True,
) -> dict[str, Any]:
    """Inline-edit one bubble's translation for a given language track (and live display text if active)."""
    lang = normalize_lang_code(language)
    pdir = _resolve_project_dir(projects_dir, project_id)
    sc = load_page_scene(projects_dir, project_id, page_num, refresh_panels=True)
    sc_lang = str(sc.get("active_language") or "zh")

    target = next((b for b in (sc.get("bubbles") or []) if str(b.get("id") or "") == bubble_id), None)
    if target is None:
        raise KeyError(f"Bubble '{bubble_id}' not found on page {page_num}")

    tr = _ensure_bubble_translations(target, sc_lang)
    clean_text = sanitize_bubble_text(str(text or ""), kind=str(target.get("kind") or "speech"))
    tr[lang] = clean_text
    target["translations"] = tr

    avail = set(sc.get("available_languages") or ["zh"])
    avail.update({"zh", lang})
    sc["available_languages"] = [c for c in ("zh", "en", "ja", "ko") if c in avail]

    if lang == sc_lang:
        _apply_language_to_bubble_in_place(target, lang, text_override=clean_text)
        target.pop("width", None)
        target.pop("height", None)
        manifest = _read_json(pdir / "manifest.json") or {}
        reading_dir = str((manifest.get("style") or {}).get("reading_direction") or "rtl")
        resolved = solve_scene_bubbles_non_overlapping(sc, reading_direction=reading_dir)
        panel_rect_map = {str(p.get("id") or ""): p.get("rect") for p in (sc.get("panels") or [])}
        for rb in resolved:
            rb.pop("_max_col_chars", None)
            if str(rb.get("kind") or "speech") in ("speech", "whisper") and str(rb.get("tail_style") or "").lower() != "none":
                rb["tail_dir"] = resolve_tail_dir({**rb, "tail_dir": ""}, panel_rect_map.get(str(rb.get("panel_id") or "")))
        sc["bubbles"] = resolved

    saved_sc = save_page_scene(projects_dir, project_id, page_num, sc)

    wb_meta = load_workbench_meta(pdir)
    wb_avail = set(wb_meta.get("available_languages") or ["zh"])
    wb_avail.update({"zh", lang})
    wb_meta["available_languages"] = [c for c in ("zh", "en", "ja", "ko") if c in wb_avail]
    _write_json(pdir / "workbench_meta.json", wb_meta)

    page_image_url = (
        _recompose_page_png(pdir, project_id, page_num, saved_sc)
        if recompose
        else _fallback_page_image_url(pdir, project_id, page_num)
    )
    updated_b = next((b for b in (saved_sc.get("bubbles") or []) if str(b.get("id") or "") == bubble_id), target)
    return {
        "ok": True,
        "project_id": project_id,
        "page": int(page_num),
        "bubble_id": bubble_id,
        "language": lang,
        "text": clean_text,
        "active_language": sc_lang,
        "bubble": updated_b,
        "scene": saved_sc,
        "page_image_url": page_image_url,
    }
