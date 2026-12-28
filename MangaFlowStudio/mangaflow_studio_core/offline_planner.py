"""Zero-LLM deterministic fallback planner for one-click novel2manga & manga2manga."""

from __future__ import annotations

import math
import re
from tempfile import TemporaryDirectory
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps, ImageStat

from .continuity_engine import (
    ContinuityTracker,
    build_character_lexicon,
    build_wardrobe_sleeve_lock_clause,
    get_continuity_llm_directive,
)
from .lettering_export import clean_web_novel_text, normalize_bubble_text, sanitize_bubble_text, smart_face_avoiding_pos

# Common Chinese surnames (single-char & compound) for accurate zero-LLM name extraction
_COMMON_SURNAMES = set(
    "王李张刘陈杨黄赵周吴徐孙马朱胡郭何高林罗郑梁谢宋唐许韩冯邓曹彭曾肖田董袁潘于蒋蔡余杜叶程苏魏吕丁任沈姚卢姜崔钟谭陆汪范金石廖贾夏韦付方白邹孟熊秦邱江尹薛闫段雷侯龙史陶黎贺顾毛郝龚邵万钱严覃武戴莫孔向汤陆顾沈陆贝陆顾季程阮"
)
# Transliteration characters frequent in sci-fi/anime/foreign names (e.g. 爱尔莎, 艾莉, 克里斯, 露西, 帕克)
_TRANSLIT_CHARS = set(
    "爱尔莎艾莉露西克里斯亚历安娜玛丽凯文杰克奥托雷恩伊娃索菲洛伊米娅娜塔莎赛琳阿斯兰雷姆拉姆零号帕贝尔德格拉莫弗卡特维尼莱"
)

_STOP_WORDS = {
    "他们", "她们", "它们", "我们", "你们", "自己", "别人", "人家", "大家", "众人", "有人", "没人",
    "什么", "怎么", "为什么", "这样", "那样", "这里", "那里", "哪里", "此时", "此刻", "这时", "那时",
    "没有", "不是", "不会", "不能", "不要", "不知", "不过", "但是", "可是", "然而", "因为", "所以",
    "如果", "虽然", "突然", "忽然", "立刻", "马上", "已经", "曾经", "正在", "开始", "继续", "终于",
    "慢慢", "轻轻", "淡淡", "微微", "冷冷", "静静", "默默", "低声", "轻声", "大声", "冷声", "满脸",
    "一脸", "满眼", "转身", "回头", "抬头", "低头", "点头", "摇头", "摆手", "伸手", "抬手", "皱眉",
    "微笑", "冷笑", "苦笑", "笑道", "说道", "问道", "喊道", "回答", "开口", "看着", "盯着", "望着",
    "看见", "听见", "觉得", "感觉", "知道", "明白", "以为", "认为", "想到", "想起", "坐在", "站在",
    "躺在", "靠在", "走在", "跑在", "沙发", "沙发上", "地上", "桌上", "窗外", "门外", "屋里", "房间",
    "客厅", "办公室", "水房", "垃圾场", "电路板", "机器人", "女仆", "手机", "电脑", "茶杯", "开水",
    "一个", "这个", "那个", "每个", "几个", "一切", "所有", "一些", "一点", "一下", "一边", "一面",
    "然后", "接着", "随后", "于是", "只好", "只能", "只是", "还是", "或者", "而且", "并且", "甚至",
    "少女", "少年", "女孩", "男孩", "女人", "男人", "女生", "男生", "声音", "语气", "眼神", "表情",
    "空气", "世界", "时间", "今天", "明天", "昨天", "第二天", "晚上", "夜晚", "清晨", "午后", "刚才",
    "在沙发", "沙发上", "他摇", "她摇", "他说", "她说", "我摇", "我说", "你看", "他看", "她看", "我看",
    "坐在旁", "一旁的", "旁边的", "面前的", "身后的", "心软", "沉默", "终究", "炫耀", "新款",
    "于是我", "于是他", "于是她", "于是不", "于是微", "黎明时", "黎明前", "黎明后", "深夜时", "黄昏时",
    "马上就", "立刻就", "正准备", "突然间", "很快就", "早就", "这就", "那就", "也就是", "马上去", "马上来", "方备件",
}
_NON_CHARACTER_NAMES = {
    "朱雀桥", "长安城", "忘情岛", "梦游江湖", "世界频道", "等级榜", "PK榜", "理工大学", "小雨家族",
    "任务", "系统", "游戏", "装备", "副本", "公会", "帮派", "技能", "经验", "属性", "论坛", "电子书", "小说", "书库",
    "江湖", "金币", "高手", "网游", "玩家", "公司",
}

_BAD_CHAR_PREFIX = set(
    "的地得了着过之所个位名群大小男女新旧好坏真假另各本该此其谁哪怎"
    "他她它我你在把被从对向和与跟替给让叫就也都还再又才只很太最挺更不没别莫每某这那几多半全整"
    "一二三四五六七八九十坐站躺走跑看听问说笑哭摇点转回抬低伸放拿打开关进出来去上下里外前后左右"
)
_BAD_CHAR_SUBSTR = ("沙发", "说道", "笑道", "问道", "回答", "摇头", "点头", "看着", "盯着", "觉得", "看见", "听见", "知道", "坐在", "站在", "躺在", "突然", "满脸", "此时", "没有", "已经", "开始", "一个", "这个", "那个", "什么", "自己", "因为", "但是", "虽然", "如果", "而且", "电路", "机器", "的大", "的小", "于是", "黎明", "其实", "当时", "同时", "有时", "马上", "立刻", "准备", "很快", "刚刚", "正在", "备件")
_NARRATOR_TAG_RE = re.compile(r"(?:说道|笑道|问道|喊道|回答道?|低声道|轻声道|冷声道|喃喃道|叹道|答道|哭道|怒道|叫道|追问道|解释道|补充道)[。！？，,.]?")
_THIRD_PERSON_NARRATION_RE = re.compile(
    r"^(?:(?:他|她|它)(?:站在|坐在|跪在|走在|看着|望着|盯着|挠挠头|转身|低头|抬头|叹了口气|笑了笑|点了一根烟|摇了摇头|点了点头|默默地?|缓缓地?)|"
    r"(?:正在|正|刚|已经|默默|缓缓|悄悄)?[^，。！？]{0,10}(?:的他|的她|它)(?:好像|似乎|把头|转过|察觉|微微|轻轻|站|坐|跪|走|看|望|盯|笑|叹|摇|点))"
)


def _clean_sentence_fragment(s: str) -> str:
    """Strip orphan leading/trailing punctuation and collapse whitespace."""
    cleaned = re.sub(r"[\r\n\t]+", " ", str(s or "")).strip()
    cleaned = re.sub(r'^[\s.,\u00b7·，。、：;:；”"\'’！？!?—\-]+', "", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    return sanitize_bubble_text(cleaned, kind="narration")


_RANK = re.compile(
    r"排行榜|等级榜|战力榜|排名榜|榜单|(?:^|\s)(?:rank|lv\.?)\s*\d+|"
    r"^(?:第?\s*[一二三四五六七八九十\d]+\s*(?:名|位|[.、]))[^。！？]{0,48}\d|"
    r"(?:等级|攻击力|防御力|经验值|生命值|属性点|战斗力)\s*[:：]?\s*\d+", re.I
)


def _is_stat_block(line: str) -> bool:
    values = re.findall(r"\d+(?:\.\d+)?", line)
    if not values:
        return bool(re.fullmatch(r".{0,12}(?:榜单|排行榜|等级榜|战力榜)[:：]?", line))
    return bool(_RANK.search(line) or (len(values) >= 4 and sum(map(len, values)) * 4 >= len(line)))


def _story_beats(text: str, title: str) -> list[str]:
    beats: list[str] = []
    clean_title = str(title or "").strip("《》 ")
    for line in text.splitlines():
        line = line.strip()
        if not line or line.strip("《》 ") == clean_title or re.fullmatch(
            r"(?:第[零〇一二三四五六七八九十百千\d]+[章回卷节]|序章|作者[:：]|小说名称[:：]|书名[:：]|内容简介[:：]|\d+\s*[～~\-—]\s*\d+).{0,48}", line
        ):
            continue
        # Skip book-title + short chapter-subtitle headers (e.g. `微微一笑很倾城 微微抢亲` without story punctuation)
        if clean_title and line.startswith(clean_title) and len(line) <= len(clean_title) + 18 and not re.search(r'[。！？!?”」』"]', line):
            continue
        if clean_title and line.startswith(clean_title + " "):
            line = line[len(clean_title):].strip()
            if not line:
                continue
        # Quoted speech can contain gameplay numbers which are meaningful dialogue.
        if _is_stat_block(line) and not re.search(r'[“「『"]', line):
            continue
        beats.extend(seg for seg in _split_into_sentences(line)
                     if not _is_stat_block(seg) or re.search(r'[“「『"]', seg))
    return beats or [""]


def _lettering_excerpt(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    prefix = text[:limit]
    breaks = list(re.finditer(r"[，。；！？、,!?]", prefix))
    if breaks and breaks[-1].end() >= limit // 2:
        out = prefix[:breaks[-1].end()].rstrip("，、, ")
    else:
        if text[limit].isascii() and text[limit].isalnum():
            prefix = re.sub(r"[A-Za-z0-9]+$", "", prefix) or re.match(r"[A-Za-z0-9]+", text)[0]
        out = prefix.rstrip("，、, （(「『“\"") + "……"
    # Strip any dangling unmatched opening parenthesis/bracket left by truncation (e.g. `过生日了（旅游就……`)
    for op, cl in (("（", "）"), ("(", ")"), ("「", "」"), ("『", "』"), ("“", "”")):
        if out.count(op) > out.count(cl):
            idx_op = out.rfind(op)
            if idx_op >= len(out) // 2:
                out = out[:idx_op].rstrip("，、, ") + ("……" if not out[:idx_op].rstrip("，、, ").endswith(("。", "！", "？", "……")) else "")
            else:
                out = out.replace(op, "", 1)
    # Trim orphaned trailing sentence-starter connectors / 1-3 char sentence stubs after terminal punctuation
    m_term = re.search(r"([。！？!?]|……)\s*([^\s。！？!?]{1,4})$", out)
    if m_term and m_term.start() >= len(out) // 2:
        tail_stub = m_term.group(2)
        if tail_stub in ("另外", "而且", "但是", "不过", "可是", "然而", "所以", "于是", "然后", "接着", "还有", "其实", "顺便", "因为", "虽然", "此外", "总之", "甚至") or len(tail_stub) <= 2:
            out = out[: m_term.start() + len(m_term.group(1))]
    return out.strip()


def _split_into_sentences(text: str) -> list[str]:
    """Split narrative text cleanly on sentence boundaries so no panel starts with stray punctuation."""
    raw = str(text or "").strip()
    if not raw:
        return []
    # Consecutive speakers often share one paragraph. A terminal mark inside
    # the closing quote ends this beat without splitting the dialogue itself.
    raw = re.sub(r'([。！？!?…][”」』"])(?=[^，。；！？!?,\n”」』])', r'\1\n', raw)
    # Match complete sentences including trailing punctuation & optional closing quotes (zero variable-width lookbehind!)
    parts = re.findall(r'(?:“[^”\n]*”|「[^」\n]*」|『[^』\n]*』|"[^"\n]*"|[^。！？!?\n“「『"])+(?:[。！？!?]+[”」』"\']*)?', raw)
    out: list[str] = []
    for p in parts:
        c = _clean_sentence_fragment(p)
        if c:
            out.append(c)
    return out or [_clean_sentence_fragment(raw)]


def _split_chunk_by_sentences(chunk: str, n_panels: int) -> list[str]:
    """Distribute sentences across `n_panels` without cutting mid-sentence or leaving stray leading commas."""
    sents = _split_into_sentences(chunk)
    if not sents:
        return [""] * max(1, n_panels)
    if len(sents) >= n_panels:
        buckets: list[list[str]] = [[] for _ in range(n_panels)]
        for idx, s in enumerate(sents):
            b_idx = min(n_panels - 1, (idx * n_panels) // len(sents))
            buckets[b_idx].append(s)
        return [" ".join(b).strip() for b in buckets]
    # Fewer sentences than panels: split longer sentences on Chinese clause punctuation (，；)
    clauses: list[str] = []
    for s in sents:
        sub = [c for c in (_clean_sentence_fragment(x) for x in re.split(r"(?<=[，；;])", s)) if c]
        clauses.extend(sub if sub and not _extract_dialogues(s) else [s])
    if len(clauses) >= n_panels:
        buckets = [[] for _ in range(n_panels)]
        for idx, c in enumerate(clauses):
            b_idx = min(n_panels - 1, (idx * n_panels) // len(clauses))
            buckets[b_idx].append(c)
        return ["".join(b).strip() for b in buckets]
    # A spare slot is a reaction or setting, never a duplicate speech bubble.
    return clauses + [""] * (n_panels - len(clauses))


def _prepare_quote_scan_text(chunk: str) -> str:
    """Clean stray unmatched closing ASCII quotes (`"` after `”` or after leading terminal punctuation)
    so they never pair across narration or swallow subsequent balanced Chinese quotes."""
    s = str(chunk or "")
    if not s:
        return s
    # Remove stray ASCII `"` glued right onto a Chinese closing quote (e.g. `？”"`)
    s = re.sub(r'([”」』])"', r"\1", s)
    # If the beat begins with the tail of an earlier split quote (`...？" 正在...`), drop that orphan closing `"`
    s = re.sub(r'^([^"\n“”「」『』]*[。！？!?…])"(?=\s*[^"\n])', r"\1", s)
    return s


def _extract_dialogues(chunk: str) -> list[str]:
    """Extract balanced spoken dialogue lines ONLY — rejecting narrator tags & third-person prose."""
    scan = _prepare_quote_scan_text(chunk)
    patterns = [r'“([^“”\n]{1,180})”|「([^「」\n]{1,180})」|『([^『』\n]{1,180})』|"([^"\n“”「」『』]{1,180})"']
    found: list[str] = []
    for pat in patterns:
        for m in re.finditer(pat, scan):
            raw = next(part for part in m.groups() if part).strip()
            if _is_stat_block(raw) or _NARRATOR_TAG_RE.search(raw) or _THIRD_PERSON_NARRATION_RE.search(raw):
                continue
            # Reject inter-quote narration caught between an unmatched closing ASCII `"` (preceded by `。！？…`)
            # and a later quote (e.g. `在想什么呢？" 正在给他泡茶的她... "`)!
            if m.group(4) is not None and (
                (m.start() > 0 and scan[m.start() - 1] in "。！？!?…")
                or re.search(r"[。！？!?]\s*(?:他|她|它)", raw)
            ):
                continue
            if any(bad in raw for bad in ("一旁的", "旁边的", "面前的", "接着说", "沉默了")):
                continue
            # Reject inline scare-quote terms/nicknames (e.g. `游戏里的“老公”`, `所谓的“考古专家”`, `新游戏“第二世界”`)
            # unless preceded by a speech cue or containing terminal/pause punctuation!
            before_ctx = scan[max(0, m.start() - 6) : m.start()]
            has_speech_punct = bool(re.search(r"[，。！？!?…~～、,.]", raw))
            has_speech_verb = bool(re.search(r"[说道问喊叫回笑道答骂叹低轻冷笑][:：]?\s*$", before_ctx))
            if not has_speech_punct and not has_speech_verb and len(raw) <= 6:
                continue
            s = sanitize_bubble_text(_clean_sentence_fragment(raw), kind="speech")
            if s and s not in found:
                found.append(s)
    return found


def _extract_dialogue_records(chunk: str, character_names: list[str] | None = None) -> list[tuple[str, str]]:
    """Return `(clean_text, speaker)` pairs using local attribution cues and turn-taking."""
    scan = _prepare_quote_scan_text(chunk)
    names = [_canonical_character_name(n) for n in (character_names or _extract_character_names(scan))]
    names = list(dict.fromkeys(n for n in names if n))
    aliases: dict[str, str] = {}
    for name in names:
        aliases[name] = name
        for alias in _character_aliases(name):
            aliases[alias] = name
    records: list[tuple[str, str]] = []
    last_speaker = ""
    quote_re = re.compile(r'“([^“”\n]{1,180})”|「([^「」\n]{1,180})」|『([^『』\n]{1,180})』|"([^"\n“”「」『』]{1,180})"')
    cues = r"说道|笑道|问道|喊道|答道|回道|发过来|发消息|发来|回消息|回过去|叫道|低声|轻声|冷声|开口"
    for match in quote_re.finditer(scan):
        raw = next((part for part in match.groups() if part), "").strip()
        if not raw or _is_stat_block(raw) or _NARRATOR_TAG_RE.search(raw) or _THIRD_PERSON_NARRATION_RE.search(raw):
            continue
        if match.group(4) is not None and (
            (match.start() > 0 and scan[match.start() - 1] in "。！？!?…")
            or re.search(r"[。！？!?]\s*(?:他|她|它)", raw)
        ):
            continue
        if any(bad in raw for bad in ("一旁的", "旁边的", "面前的", "接着说", "沉默了")):
            continue
        before = scan[max(0, match.start() - 70) : match.start()]
        after = scan[match.end() : match.end() + 70]
        has_punct = bool(re.search(r"[，。！？!?…~～、,.]", raw))
        has_verb = bool(re.search(rf"(?:{cues})[:：]?\s*$", before))
        if not has_punct and not has_verb and len(raw) <= 6:
            continue
        text = sanitize_bubble_text(_clean_sentence_fragment(raw), kind="speech")
        if not text:
            continue
        vocative = ""
        voc_match = re.match(r"([\u4e00-\u9fffA-Za-z]{2,10})[，,、]", text)
        if voc_match:
            vocative = aliases.get(voc_match.group(1), _canonical_character_name(voc_match.group(1)))

        speaker = ""
        # A channel handle is a useful attribution cue, even though it is not
        # promoted into the visual character bible.
        channel = re.search(r"世界[』】]?\s*\[([^\]]{2,32})\]", before[-36:])
        if channel:
            speaker = channel.group(1).strip()
        else:
            for name in sorted(aliases, key=len, reverse=True):
                canonical = aliases[name]
                if canonical == vocative:
                    continue
                if re.search(re.escape(name) + rf"(?:就)?(?:{cues})", before + after):
                    speaker = canonical
                    break
                if re.search(re.escape(name) + r"\s*[:：]", before[-24:]):
                    speaker = canonical
                    break
        if not speaker:
            turns = [n for n in names if n != vocative]
            if turns:
                if last_speaker in turns and len(turns) > 1:
                    speaker = turns[(turns.index(last_speaker) + 1) % len(turns)]
                else:
                    speaker = turns[len(records) % len(turns)]
        if speaker and speaker in names:
            last_speaker = speaker
        records.append((text, speaker))
    return records


def infer_tail_target(
    speaker: str,
    character_names: list[str],
    dialogue_index: int = 0,
    total_dialogues: int = 1,
    reading_direction: str = "rtl",
) -> tuple[float, float]:
    """Place a deterministic mouth target from cast order instead of a fixed page center."""
    cast = list(dict.fromkeys(_canonical_character_name(n) for n in character_names if n))
    speaker_name = _canonical_character_name(speaker)
    cast_idx = cast.index(speaker_name) if speaker_name in cast else max(0, dialogue_index)
    if len(cast) >= 2:
        rtl = str(reading_direction).lower() != "ltr"
        first_side = (cast_idx % 2 == 0 and rtl) or (cast_idx % 2 == 1 and not rtl)
        x = 0.72 if first_side else 0.28
    else:
        x = 0.72 if (dialogue_index % 2 == 0) else 0.28
    y = 0.40 + min(2, max(0, dialogue_index)) * 0.11
    if total_dialogues > 2:
        y = min(0.66, y + (dialogue_index / max(1, total_dialogues - 1) - 0.5) * 0.08)
    return (round(max(0.12, min(0.88, x)), 3), round(max(0.18, min(0.78, y)), 3))


def _is_plausible_cn_name(cand: str, *, allow_translit: bool = True) -> bool:
    if not cand or len(cand) < 2 or len(cand) > 4:
        return False
    if cand in _STOP_WORDS or cand in _NON_CHARACTER_NAMES:
        return False
    if "老半天" in cand or "怎么回事" in cand or (cand.startswith("微微") and len(cand) > 2):
        return False
    # Explicitly reject broken possessive/particle/modifier fragments like "的大姐", "的小孩" (BB-QA-R2-03)
    if cand[0] in ("的", "地", "得", "了", "着", "过", "之", "所", "个", "位", "名", "群"):
        return False
    if any(sub in cand for sub in _BAD_CHAR_SUBSTR):
        return False
    # Prefix honorific / familiar names: 小王, 老张, 阿林 (strictly requires real surname!)
    if len(cand) == 2 and cand[0] in ("小", "老", "阿") and cand[1] in _COMMON_SURNAMES:
        return True
    # Suffix title names: 张哥, 林姐, 王总, 陈博士, 苏老师, 李叔, 王姨 (must start with a real Chinese surname!)
    m_suf = re.fullmatch(r"([\u4e00-\u9fff]{1,2})(?:哥|姐|总|叔|姨|伯|博士|老师|教授|队长|经理|先生|小姐)", cand)
    if m_suf:
        stem = m_suf.group(1)
        if stem[0] in _COMMON_SURNAMES and stem[0] not in _BAD_CHAR_PREFIX and not any(ch in "的地得了着过大中小老" for ch in stem):
            return True
        return False
    if cand[0] in _BAD_CHAR_PREFIX:
        return False
    if cand[-1] in set("的地得了着过在把被从对向和与呢吧吗呀啊哦嗯哈摇说笑看听问答走跑坐站躺上中下里外我你他她它时前后间就也都还再又才只很太最挺更不没别"):
        return False
    # Transliterated foreign/sci-fi names (e.g. 爱尔莎, 艾莉丝, 克里斯)
    if allow_translit and len(cand) in (2, 3, 4):
        translit_hits = sum(1 for ch in cand if ch in _TRANSLIT_CHARS)
        if translit_hits >= 2:
            return True
    # Authentic Chinese surname + 1-2 given name chars
    if len(cand) in (2, 3) and cand[0] in _COMMON_SURNAMES:
        return True
    return False


def _extract_character_names(text: str) -> list[str]:
    """Cleanly extract up to 3 authentic character names from Chinese/English prose (zero garbage phrases)."""
    scores: dict[str, int] = {}
    body = str(text or "")

    # 1. Familiar / titled names anywhere in text (小王, 老张, 阿明, 陈博士, 林姐)
    for m in re.finditer(r"([小老阿][\u4e00-\u9fff]|[\u4e00-\u9fff]{1,2}(?:博士|老师|教授|先生|小姐|队长|经理|[哥姐总叔姨]))", body):
        cand = m.group(1)
        if _is_plausible_cn_name(cand):
            scores[cand] = scores.get(cand, 0) + 3

    # 2. Names immediately preceding speech/action verbs (bounded cleanly by punctuation/whitespace/pronoun)
    verb_pat = (
        r"(?:^|[\s，。！？；：、“”「」『』《》（）()他她它我你和与向对把被从])"
        r"([\u4e00-\u9fff]{2,4})"
        r"(?:说道|笑道|问道|喊道|答道|叹道|回答|低声|轻声|冷声|开口|微笑|沉默|跪在|跪倒|倒地|一动不动|昏迷|晕倒|冲到|冲进|跑进|恳求|盯着|看着|望着|转身|点头|摇头|叹了口气|炫耀|独自|心急|因|走|跑|伸手|抬头|低头|抱着|拉着|轻轻|慢慢)"
    )
    for m in re.finditer(verb_pat, body):
        cand = m.group(1)
        if _is_plausible_cn_name(cand):
            scores[cand] = scores.get(cand, 0) + 4

    # 3. Repeated or 3-char transliterated / sci-fi 2-4 char names (e.g. 爱尔莎, 艾莉丝, 克里斯)
    translit_run = re.compile(r"[" + "".join(_TRANSLIT_CHARS) + r"]{2,4}")
    t_counts: dict[str, int] = {}
    for m in translit_run.finditer(body):
        cand = m.group(0)
        if _is_plausible_cn_name(cand, allow_translit=True):
            t_counts[cand] = t_counts.get(cand, 0) + 1
    for cand, cnt in t_counts.items():
        if cnt >= 2 or len(cand) >= 3 or cand in scores:
            scores[cand] = scores.get(cand, 0) + cnt * 3

    # 4. Quoted vocatives like 「爱尔莎，...」 or “老张，...”
    for m in re.finditer(r"[「“]([\u4e00-\u9fff]{2,3})[，,！!？?]", body):
        cand = m.group(1)
        if _is_plausible_cn_name(cand):
            scores[cand] = scores.get(cand, 0) + 3

    # Game IDs and names introduced by an explicit game/narration cue do not
    # follow the Chinese-surname pattern. Keep them when the surrounding prose
    # clearly marks a person or avatar, while leaving ordinary noun phrases out.
    for pat in (
        r"[“「]([\u4e00-\u9fff]{3,8}(?:[A-Za-z]{2,10})?)[”」](?=(?:是|骑上|发|站|结婚|离婚))",
        r"(?<![\u4e00-\u9fff])([\u4e00-\u9fff]{3,8}(?:[A-Za-z]{2,10})?)(?:就)?(?=(?:发过来|发消息|发来|说道|问道|回消息|回过去))",
        r"(?<![\u4e00-\u9fff])([\u4e00-\u9fff]{3,8})(?=不要脸)",
    ):
        for m in re.finditer(pat, body):
            cand = m.group(1)
            if (
                cand not in _STOP_WORDS
                and cand not in _NON_CHARACTER_NAMES
                and not cand.startswith("微微")
                and "老半天" not in cand
                and not any(bad in cand for bad in _BAD_CHAR_SUBSTR)
            ):
                scores[cand] = scores.get(cand, 0) + 8

    # Frequent two-syllable game handles are often longer than a surname-shaped
    # token, so preserve the complete handle when the prefix is repeated in text.
    for m in re.finditer(r"(?:小雨|雷神)[\u4e00-\u9fff]{2}", body):
        cand = m.group(0)
        if cand not in _NON_CHARACTER_NAMES:
            scores[cand] = scores.get(cand, 0) + 5

    # Opening-chapter protagonist anchoring: characters introduced in the opening 2,500 chars of a long
    # novel receive an opening-presence bonus so minor late-book handles never crowd out the protagonist!
    opening = body[:2500]
    for cand in list(scores):
        op_cnt = opening.count(cand)
        if op_cnt >= 1:
            scores[cand] += min(40, op_cnt * 12)
    # Support short given-name mentions (e.g. `微微` supporting `贝微微`) when the full name exists in text
    for full_cand in list(scores):
        if len(full_cand) == 3 and full_cand[0] in _COMMON_SURNAMES:
            given = full_cand[1:]
            if given and opening.count(given) >= 3:
                scores[full_cand] += min(50, opening.count(given) * 6)

    # Repeated surname-shaped names are useful when a novel introduces a full
    # name in narration rather than immediately before a speech verb.
    for surname in _COMMON_SURNAMES:
        for m in re.finditer(re.escape(surname) + r"[\u4e00-\u9fff]{1,2}", body):
            cand = m.group(0)
            if _is_plausible_cn_name(cand) and body.count(cand) >= 2:
                scores[cand] = scores.get(cand, 0) + 2 + (8 if cand in opening else 0)

    # 5. English capitalized speaker names
    eng_stop = {"The", "This", "That", "There", "Here", "When", "Then", "After", "Before", "Suddenly", "Chapter"}
    for m in re.finditer(r"\b([A-Z][a-z]{2,12})\s+(?:said|asked|whispered|shouted|looked|smiled|replied|nodded)\b", body):
        name = m.group(1)
        if name not in eng_stop:
            scores[name] = scores.get(name, 0) + 4

    # Deduplicate overlapping substrings (prefer full multi-char handle over truncated 3-char prefix like 雷神妮 vs 雷神妮妮)
    for short_cand in list(scores):
        if len(short_cand) <= 3 and any(
            long_cand != short_cand and long_cand.startswith(short_cand) and len(long_cand) >= 4
            for long_cand in scores
        ):
            scores.pop(short_cand, None)
    ranked = sorted(scores.items(), key=lambda kv: (-kv[1], -len(kv[0])))
    chosen: list[str] = []
    for name, _ in ranked:
        if any(name in existing or existing in name for existing in chosen):
            continue
        chosen.append(name)
        if len(chosen) >= 6:
            break
    return chosen


def _canonical_character_name(name: str) -> str:
    """Collapse common avatar/vocative aliases onto a stable visual-bible name."""
    value = str(name or "").strip()
    if value in {"微微", "芦苇微微"}:
        return "贝微微"
    if value.lower() in {"小雨yaoyao", "yaoyao"}:
        return "小雨妖妖"
    return value


def _character_aliases(name: str) -> list[str]:
    canon = _canonical_character_name(name)
    if canon == "贝微微":
        return ["微微", "芦苇微微"]
    if canon == "小雨妖妖":
        return ["小雨YaoYao", "YaoYao"]
    return []


def infer_character_visual_slots(name: str, story_text: str, gender: str = "1girl", idx: int = 0) -> dict[str, Any]:
    """Derive differentiated character costume & hairstyle anchors from the source's actual world & cues."""
    body = str(story_text or "")
    game = bool(re.search(r"游戏|网游|女侠|劲装|忘情岛|骑马|武侠|江湖|大刀|持刀|红衣", body))
    red = bool(re.search(r"红衣|红色|红装|红裙", body))
    campus = bool(re.search(r"宿舍|寝室|上铺|学生|校园|大学|理工大学|校服|电脑", body))

    # Distinct visual variants per character index so multi-character casts never clone identical hair/outfits
    girl_heads = (
        "expressive dark brown eyes and long silky black hair tied half-up for combat",
        "warm chestnut eyes and wavy shoulder-length brown hair with a small pearl hairpin",
        "bright amber eyes and lively twin-tail or high-ponytail dark brown hair",
        "gentle dark eyes and sleek bob-cut black hair with side bangs",
    )
    boy_heads = (
        "sharp composed dark eyes, clean masculine jawline, neatly layered black hair",
        "confident dark brown eyes, defined jawline, slightly swept-back dark hair",
        "calm grey-brown eyes, short cropped dark hair, clean eyebrows",
    )
    girl_wuxia_outfits = (
        ("red hanfu wuxia tunic with a fitted gold-trimmed martial sash", "dark fitted trousers and sturdy riding boots", "distinctive crimson martial-hero silhouette with a red sash"),
        ("pale lavender-white embroidered silk hanfu dress with flowing ribbons", "layered pale silk skirt and embroidered cloth shoes", "delicate lotus hair ornament and flowing silk sleeves"),
        ("emerald-teal agile martial tunic with a braided waist belt", "dark travel leggings and laced martial boots", "woven jade waist tassel"),
        ("soft peach-cream hanfu jacket with wide pleated sleeves", "ivory pleated skirt and light boots", "small gilded hairpin"),
    )
    girl_campus_outfits = (
        ("crisp white button shirt under a dark navy cardigan", "dark pleated skirt or jeans and white canvas sneakers", "simple silver wristwatch"),
        ("soft cream knit sweater with a plaid scarf", "denim jeans and warm loafers", "small woven shoulder bag"),
        ("light sky-blue hoodie over a white tee", "casual dark shorts and sporty sneakers", "colorful hair clip"),
        ("mint-green collared blouse with rolled sleeves", "beige midi skirt and flat shoes", "delicate canvas tote strap"),
    )
    boy_wuxia_outfits = (
        ("deep indigo-white scholar-swordsman hanfu robe with silver trim", "dark trousers and tall martial boots", "clean indigo-white sash and jade pendant"),
        ("charcoal-black tailored wuxia coat with muted bronze clasps", "dark fitted trousers and leather travel boots", "restrained dark leather bracers"),
    )

    head_f = girl_heads[idx % len(girl_heads)]
    head_m = boy_heads[idx % len(boy_heads)]
    is_heroine = _canonical_character_name(name) == "贝微微" or (idx == 0 and red)

    if game and gender == "1girl":
        u, l, anc = girl_wuxia_outfits[0 if is_heroine else (1 + (idx % (len(girl_wuxia_outfits) - 1)))]
        cu, cl, _ = girl_campus_outfits[idx % len(girl_campus_outfits)]
        state_variants = {"game_avatar": f"{u}, {l}"}
        if campus:
            state_variants["real_world"] = f"{cu}, {cl}"
        return {"head": head_f, "upper": u, "lower": l, "signature_anchor": anc, "state_variants": state_variants}
    if game:
        u, l, anc = boy_wuxia_outfits[idx % len(boy_wuxia_outfits)]
        return {
            "head": head_m,
            "upper": u,
            "lower": l,
            "signature_anchor": anc,
            "state_variants": {"game_avatar": f"{u}, {l}"},
        }
    if campus and gender == "1girl":
        cu, cl, anc = girl_campus_outfits[idx % len(girl_campus_outfits)]
        return {
            "head": head_f,
            "upper": cu,
            "lower": cl,
            "signature_anchor": anc,
            "state_variants": {"real_world": f"{cu}, {cl}"},
        }
    if gender == "1boy":
        return {
            "head": head_m,
            "upper": "plain collared shirt under a dark casual jacket" if idx % 2 == 0 else "charcoal knit pullover over a crisp white shirt",
            "lower": "dark trousers and simple sneakers",
            "signature_anchor": "subtle metal collar pin" if idx % 2 == 0 else "matte wristwatch",
            "state_variants": {},
        }
    return {
        "head": head_f,
        "upper": "plain knit top with a practical casual jacket" if idx % 2 == 0 else "cream cardigan over a simple blouse",
        "lower": "dark trousers and flat shoes",
        "signature_anchor": "small practical hair ribbon" if idx % 2 == 0 else "delicate pendant",
        "state_variants": {},
    }


def infer_character_gender_tag(name: str, story_text: str, idx: int = 0) -> str:
    """Infer '1girl' vs '1boy' from Chinese name/title cues and post-name pronoun co-occurrence (not blind idx%2!)."""
    nm = str(name or "").strip()
    if any(
        k in nm
        for k in (
            "姐", "妹", "姨", "妈", "母", "小姐", "女孩", "少女", "女仆", "女侠", "公主", "女神",
            "莎", "莉", "娜", "露", "琳", "娅", "菲", "艾", "晓",
            "微", "妖", "妮", "青", "绵", "嫣", "瑶", "雪", "晴", "柔", "萱", "婷", "媛", "美", "娇", "婉", "怡", "欣", "雅", "琪", "茜", "莹", "灵", "樱",
        )
    ):
        return "1girl"
    if any(
        k in nm
        for k in (
            "老", "哥", "叔", "伯", "爸", "父", "先生", "公子", "少爷", "大哥", "老大", "兄弟", "大叔", "老公", "新郎",
            "肖奈", "真水", "小毛", "帕克", "小王", "小李", "小张", "小陈", "小刘",
        )
    ):
        return "1boy"
    body = str(story_text or "")
    female_hits = 0
    male_hits = 0
    # Use post-name window (and short 6-char immediate pre-title check) so preceding subjects like
    # `他要和小雨妖妖结婚` never misattribute the groom's `他` to the bride!
    for m in re.finditer(re.escape(nm), body):
        post_win = body[m.end() : min(len(body), m.end() + 42)]
        pre_short = body[max(0, m.start() - 6) : m.start()]
        female_hits += post_win.count("她") + (
            2 if any(w in post_win or w in pre_short for w in ("少女", "女孩", "女生", "美女", "校花", "女侠", "女仆", "连衣裙", "漂亮", "新娘", "老婆")) else 0
        )
        male_hits += post_win.count("他") + (
            2 if any(w in post_win or w in pre_short for w in ("少年", "男人", "男子", "男生", "帅哥", "胡须", "大神", "新郎", "老公")) else 0
        )
    if female_hits > male_hits:
        return "1girl"
    if male_hits > female_hits:
        return "1boy"
    return "1girl" if idx % 2 == 0 else "1boy"


def infer_locations_from_story(story_text: str, title: str, is_mono: bool) -> list[dict[str, Any]]:
    """Infer 1-2 context-relevant LocationBible dicts matching the novel's actual genre & setting."""
    candidates: list[tuple[str, str, str, str, str]] = [
        (
            r"宿舍|寝室|上铺|宿舍宽带|理工大学|电脑前|洗手间",
            "大学宿舍电脑桌",
            "day",
            "soft daylight and cool monitor glow inside a lived-in student room",
            "university dorm room with bunk beds, shared desks, a computer monitor and a student chair",
        ),
        (
            r"忘情岛|梦游江湖|武侠网游|红衣女侠|长安城|朱雀桥|江湖",
            "梦游江湖·忘情岛与朱雀桥",
            "evening",
            "moonlit game-world atmosphere with lanterns reflecting on water and crisp wuxia silhouettes",
            "fantasy wuxia online-game island and stone bridge, lantern-lit water, horse paths and an open martial-hero stage",
        ),
        (
            r"游戏|网游|帮派|世界频道|等级榜|PK榜",
            "梦游江湖武侠网游世界",
            "day",
            "clean game-world daylight with readable spatial depth and restrained interface glow",
            "stylized wuxia MMORPG environment with an open town square, distant mountains and uncluttered game-world depth",
        ),
        (
            "空轨|列车|车厢|地铁|通勤",
            "近未来空轨车厢",
            "morning",
            "bright sunlit elevated transit daylight streaming through wide panoramic train windows",
            "sleek futuristic elevated monorail train interior with hanging handrails, commuters, skyline view outside glass",
        ),
        (
            "总部|客服|售后|柜台|市政局|服务台",
            "机器人售后总部",
            "day",
            "sterile cool cyan-white architectural fluorescent lighting reflecting off glass counters",
            "minimalist futuristic corporate robotics service counter behind sleek blue-tinted glass partitions",
        ),
        (
            r"机修|维修铺|零件铺|工作台|车库|地下维修|地下黑市",
            "地下机修工作室",
            "evening",
            "warm amber tungsten work lamps cutting through dusty underground shadows",
            "cluttered underground robotics repair workshop with scarred metal workbench, soldering tools, shelves of salvaged vintage robot parts",
        ),
        (
            r"机器人|电路板|义体|仿生人|机甲|全息终端|烧录",
            "实验工作室",
            "evening",
            "cool cyan monitor glow mixed with warm desk lamp rim lighting",
            "futuristic electronics workbench with circuit boards, soldering tools, diagnostic displays, humming server racks",
        ),
        (
            "垃圾场|废墟|高崖|荒野|废品|残骸",
            "废墟高崖",
            "dusk",
            "dramatic overcast twilight piercing heavy clouds over metallic silhouettes",
            "sprawling scrapyard cliffside overlooking a hazy megacity skyline with scattered metallic debris",
        ),
        (
            "办公室|水房|茶水间|工位|会议室|写字楼|打卡",
            "现代办公区",
            "day",
            "crisp fluorescent office lighting balanced with bright glass-curtain daylight",
            "sleek contemporary office pantry and workstation corridor with glass partitions, water dispenser, desks",
        ),
        (
            "沙发|客厅|卧室|家里|厨房|公寓|阳台|玄关",
            "公寓客厅",
            "evening",
            "soft warm indoor ceiling light casting gentle shadows across cozy furnishings",
            "intimate modern apartment living room with fabric sofa, coffee table, kitchen counter, framed window",
        ),
        (
            "古桥|客栈|修仙|道观|青石|灯笼|酒楼|竹林",
            "古风江湖桥市",
            "night",
            "warm glowing paper lantern light reflecting across dark water and stone",
            "traditional Chinese arched stone bridge, carved wooden eaves, hanging red lanterns, drifting mist",
        ),
        (
            "教室|校园|学校|黑板|课桌|操场|天台|大学",
            "大学校园",
            "day",
            "bright afternoon window sunlight casting diagonal shadows across wooden desks",
            "high school classroom with wooden desks, chalkboard, tall sunlit windows and fluttering curtains",
        ),
        (
            "咖啡|茶馆|餐厅|吧台",
            "咖啡馆",
            "afternoon",
            "warm cozy interior lamp lighting filtering through street-facing glass windows",
            "intimate vintage cafe with wooden booths, pendant lights, steaming porcelain cups",
        ),
        (
            "霓虹|都市夜景|深夜街道|路灯|街道|雨伞",
            "城市夜街",
            "night",
            "dramatic neon rim lighting and wet asphalt reflections under deep night shadows",
            "atmospheric urban night street with glowing signboards, streetlamps, reflections on wet pavement",
        ),
        (
            "古堡|宫殿|神殿|遗迹|城墙|森林|树林|山谷",
            "古老遗迹",
            "dusk",
            "dramatic shafts of light piercing towering stone pillars and dense foliage",
            "grand weathered stone ruins with carved arches, mossy masonry, atmospheric mist",
        ),
    ]
    found: list[dict[str, Any]] = []
    for pat, name, tod, lighting, arch in candidates:
        if re.search(pat, story_text):
            found.append(
                {
                    "id": f"loc_{len(found) + 1}",
                    "name": name,
                    "time_of_day": tod,
                    "lighting": lighting,
                    "architecture_and_props": arch,
                    "danbooru_tags": f"detailed_background, {tod}, atmospheric_perspective",
                    "monochrome_translation": "crisp architectural ink lines with balanced halftone shadows" if is_mono else "",
                }
            )
            if len(found) >= 5:
                break
    if not found:
        found.append(
            {
                "id": "loc_main",
                "name": f"{title} 主场景",
                "time_of_day": "day",
                "lighting": "cinematic directional manga lighting with clear shadow separation",
                "architecture_and_props": "detailed anime manga setting matching the story atmosphere",
                "danbooru_tags": "detailed_background, atmospheric_perspective",
                "monochrome_translation": "crisp architectural ink lines with subtle halftone shadows" if is_mono else "",
            }
        )
    return found


def _guess_shot_role(panel_idx: int, total_panels: int, is_cover: bool, text_snippet: str) -> str:
    if is_cover and panel_idx == 0:
        return "cover"
    if panel_idx == 0:
        return "establishing"
    if panel_idx == total_panels - 1 and any(k in text_snippet for k in ("！", "!", "轰", "炸", "冲", "斩", "吼", "怒")):
        return "impact"
    if panel_idx == total_panels - 1 and _BATTLE.search(text_snippet):
        return "impact"
    cycle = ["medium", "closeup", "full", "insert", "impact"]
    return cycle[(panel_idx - 1) % len(cycle)]


def _build_page_turn_hook(
    page_text: str,
    page_no: int,
    is_last: bool = False,
    used_hooks: set[str] | None = None,
) -> str:
    """Create a short, non-repeating page-turn promise from the strongest event in the page excerpt."""
    text = clean_web_novel_text(page_text)
    used = used_hooks if used_hooks is not None else set()
    candidates: list[str] = []
    if re.search(r"世界|频道|火星文|围观|刷屏|议论", text):
        candidates.append("世界频道瞬间炸锅，围观人群正把视线聚焦到她身上……")
    if re.search(r"抢亲|朱雀桥|婚礼", text):
        candidates.append("朱雀桥上的婚礼即将开场，微微会出手吗？")
    if re.search(r"离婚|忘情岛", text):
        candidates.append("离婚消息落下，她真的会走进忘情岛吗？")
    if re.search(r"红衣女侠|骑上马|大刀", text):
        candidates.append("红衣女侠踏上江湖，下一步将遇见谁？")
    if re.search(r"美女|花瓶|学识|容貌|眉眼", text):
        candidates.append("风波背后，她真正的心思才刚开始浮现。")
    if re.search(r"宿舍|电脑|上铺|校园", text):
        candidates.append("屏幕另一端的消息，正在改变现实里的夜晚。")
    if re.search(r"惊|突然|大喊|喷", text):
        candidates.append("情绪骤然失控，下一格将揭开真正的反应。")
    if is_last:
        candidates.append("故事暂告一段落，更大的转折已悄然逼近。")
    candidates.append(f"第{page_no}页的选择还未结束，答案留到下一页。")

    chosen = next((c for c in candidates if c not in used), candidates[-1])
    used.add(chosen)
    return chosen


# 6 Canonical Professional Mangaka Koma-wari (コマ割り) & Lyrical Ma (間) Polygon Templates
# Coordinates are strictly clockwise convex polygons in normalized [0..1] page space (RTL order; auto-mirrored for LTR).
KOMA_DIAGONAL_TEMPLATES_SPEC: dict[str, list[tuple[str, list[tuple[float, float]]]]] = {
    "trapezoid_shock_5p": [
        ("establishing", [(0.035, 0.025), (0.965, 0.025), (0.965, 0.305), (0.035, 0.305)]),
        ("medium", [(0.515, 0.320), (0.965, 0.320), (0.965, 0.602), (0.475, 0.602)]),
        ("medium", [(0.035, 0.320), (0.497, 0.320), (0.457, 0.602), (0.035, 0.602)]),
        ("closeup", [(0.284, 0.620), (0.965, 0.620), (0.965, 0.975), (0.704, 0.975)]),
        # P5: Sudden Shock Trapezoid / Near-Triangle Wedge Cut (razor-pinched top apex exploding downward!)
        ("impact", [(0.035, 0.620), (0.258, 0.620), (0.678, 0.975), (0.035, 0.975)]),
    ],
    "diagonal_action_4p": [
        ("impact", [(0.035, 0.025), (0.965, 0.025), (0.965, 0.235), (0.035, 0.375)]),
        ("full", [(0.575, 0.310), (0.965, 0.251), (0.965, 0.750), (0.445, 0.672)]),
        ("closeup", [(0.035, 0.391), (0.555, 0.313), (0.427, 0.669), (0.035, 0.610)]),
        ("impact", [(0.035, 0.626), (0.965, 0.766), (0.965, 0.975), (0.035, 0.975)]),
    ],
    "wedge_reveal_4p": [
        ("medium", [(0.515, 0.025), (0.965, 0.025), (0.965, 0.285), (0.515, 0.285)]),
        ("closeup", [(0.035, 0.025), (0.497, 0.025), (0.497, 0.285), (0.035, 0.285)]),
        ("insert", [(0.035, 0.302), (0.965, 0.302), (0.965, 0.425), (0.035, 0.565)]),
        ("impact", [(0.035, 0.582), (0.965, 0.442), (0.965, 0.975), (0.035, 0.975)]),
    ],
    "diagonal_slash_3p": [
        ("establishing", [(0.035, 0.025), (0.965, 0.025), (0.965, 0.245), (0.035, 0.425)]),
        ("closeup", [(0.035, 0.443), (0.965, 0.263), (0.965, 0.515), (0.035, 0.695)]),
        ("impact", [(0.035, 0.713), (0.965, 0.533), (0.965, 0.975), (0.035, 0.975)]),
    ],
    "lyrical_wide_opener_4p": [
        # P1: 34% ultra-wide wordless scenic opener + generous Ma (間) pause gutter!
        ("establishing", [(0.035, 0.025), (0.965, 0.025), (0.965, 0.365), (0.035, 0.365)]),
        ("medium", [(0.445, 0.391), (0.965, 0.391), (0.965, 0.675), (0.445, 0.675)]),
        ("insert", [(0.035, 0.391), (0.425, 0.391), (0.425, 0.675), (0.035, 0.675)]),
        ("medium", [(0.035, 0.695), (0.965, 0.695), (0.965, 0.975), (0.035, 0.975)]),
    ],
    "full_page_finale_splash_1p": [
        # Museum-grade full-page emotional finale splash with dedicated bottom 14% caption reserve
        ("impact", [(0.030, 0.025), (0.970, 0.025), (0.970, 0.975), (0.030, 0.975)]),
    ],
}

DIAGONAL_TEMPLATE_IDS = frozenset(
    {"trapezoid_shock_5p", "diagonal_action_4p", "wedge_reveal_4p", "diagonal_slash_3p"}
)

SHOCK_CUT_CUES_RE = re.compile(
    r"突然|猛然|骤然|碎裂|尖叫|跌落|故障|短路|炸裂|一拳|轰|剧变|惊变|失控|打翻|倒地|碰撞|闪爆|惊呼|"
    r"suddenly|shatter|crash|short[\s-]*circuit|spark|collapse|explod|scream|punch|shock",
    re.I,
)

EMOTIONAL_BREATH_CUES_RE = re.compile(
    r"夕阳|晚风|沉默|静静|凝望|天空|云|海风|雨滴|回眸|眼泪|微笑|告别|永恒|记忆|时光|"
    r"sunset|breeze|silence|quiet|sky|clouds|rain|tears|farewell|memory|horizon",
    re.I,
)


def _polygon_area_px(poly: list[tuple[float, float]]) -> float:
    n = len(poly)
    if n < 3:
        return 0.0
    s = 0.0
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        s += x0 * y1 - x1 * y0
    return abs(s) * 0.5


def materialize_studio_template(template_id: str, style: Any) -> list[Any]:
    """Materialize either a MangaFlowStudio pro koma-wari / cast-aware template or a base `mangaflow` template."""
    from mangaflow.core.models import PanelRole
    from mangaflow.director.templates import TemplateSlot, materialize_template
    from .panel_ops import pick_moss_panel_size

    cw = int(getattr(style, "page_width", 1240) or 1240)
    ch = int(getattr(style, "page_height", 1754) or 1754)
    m = int(getattr(style, "margin", 44) or 44)
    tg = int(getattr(style, "tier_gutter", 28) or 28)
    cg = int(getattr(style, "col_gutter", 14) or 14)
    usable_w = max(200, cw - 2 * m)
    usable_h = max(200, ch - 2 * m)
    is_rtl = str(getattr(getattr(style, "reading_direction", "rtl"), "value", getattr(style, "reading_direction", "rtl"))).lower() != "ltr"

    if template_id in KOMA_DIAGONAL_TEMPLATES_SPEC:
        spec_list = KOMA_DIAGONAL_TEMPLATES_SPEC[template_id]
        out_poly_slots: list[TemplateSlot] = []
        for idx, (role_name, norm_verts) in enumerate(spec_list, start=1):
            verts_used = list(norm_verts)
            if not is_rtl:
                # Mirror horizontally across x=0.5 and reverse winding to stay clockwise in LTR reading direction!
                verts_used = [(round(1.0 - vx, 4), vy) for vx, vy in reversed(verts_used)]
            poly_px = [(round(vx * cw, 2), round(vy * ch, 2)) for vx, vy in verts_used]
            xs = [p[0] for p in poly_px]
            ys = [p[1] for p in poly_px]
            rx = max(0, int(math.floor(min(xs))))
            ry = max(0, int(math.floor(min(ys))))
            rw = max(80, int(math.ceil(max(xs))) - rx)
            rh = max(80, int(math.ceil(max(ys))) - ry)
            gw, gh = pick_moss_panel_size(rw, rh)
            ar_val = rw / max(1.0, float(rh))
            ar_str = "2:1" if ar_val >= 1.85 else ("16:9" if ar_val >= 1.55 else ("4:3" if ar_val >= 1.18 else ("1:1" if ar_val >= 0.88 else "3:4")))
            area_pct = max(5, min(100, int(round(100.0 * _polygon_area_px(poly_px) / max(1.0, float(usable_w * usable_h))))))
            try:
                role_enum = PanelRole(role_name)
            except Exception:
                role_enum = PanelRole.MEDIUM
            out_poly_slots.append(
                TemplateSlot(
                    index_in_page=idx,
                    polygon=poly_px,
                    rect=(rx, ry, rw, rh),
                    bleed=False,
                    suggested_role=role_enum,
                    gen_size=(gw, gh),
                    aspect_ratio=ar_str,
                    area_share_pct=area_pct,
                )
            )
        return out_poly_slots

    def _slot(idx: int, x: int, y: int, w: int, h: int, role: PanelRole) -> TemplateSlot:
        gw, gh = pick_moss_panel_size(w, h)
        ar_val = w / max(1.0, float(h))
        ar_str = "2:1" if ar_val >= 1.85 else ("16:9" if ar_val >= 1.55 else ("4:3" if ar_val >= 1.18 else ("1:1" if ar_val >= 0.88 else "3:4")))
        poly = [(float(x), float(y)), (float(x + w), float(y)), (float(x + w), float(y + h)), (float(x), float(y + h))]
        area_pct = max(5, min(100, int(round(100.0 * (w * h) / max(1.0, float(usable_w * usable_h))))))
        return TemplateSlot(
            index_in_page=idx,
            polygon=poly,
            rect=(x, y, w, h),
            bleed=False,
            suggested_role=role,
            gen_size=(gw, gh),
            aspect_ratio=ar_str,
            area_share_pct=area_pct,
        )

    if template_id == "wide_crowd_4_asymmetric":
        # 3-tier 4-panel layout: Row 1 full-width establishing, Row 2 asymmetric 63%/37%
        # (wide horizontal slot for 3-character ensemble + intimate portrait slot for solo reaction),
        # Row 3 full-width 2:1 climax!
        row1_h = int(round((usable_h - 2 * tg) * 0.29))
        row2_h = int(round((usable_h - 2 * tg) * 0.35))
        row3_h = usable_h - 2 * tg - row1_h - row2_h
        y1 = m
        y2 = y1 + row1_h + tg
        y3 = y2 + row2_h + tg
        wide_w = int(round((usable_w - cg) * 0.63))
        narrow_w = usable_w - cg - wide_w
        if is_rtl:
            s2_x, s3_x = m + narrow_w + cg, m
        else:
            s2_x, s3_x = m, m + wide_w + cg
        return [
            _slot(1, m, y1, usable_w, row1_h, PanelRole.ESTABLISHING),
            _slot(2, s2_x, y2, wide_w, row2_h, PanelRole.MEDIUM),
            _slot(3, s3_x, y2, narrow_w, row2_h, PanelRole.CLOSEUP),
            _slot(4, m, y3, usable_w, row3_h, PanelRole.IMPACT),
        ]

    if template_id == "wide_group_3_cinematic":
        # 3 full-width generous horizontal tiers (zero narrow columns -> ideal when multiple beats have >=3 chars!)
        r1 = int(round((usable_h - 2 * tg) * 0.31))
        r2 = int(round((usable_h - 2 * tg) * 0.36))
        r3 = usable_h - 2 * tg - r1 - r2
        y1 = m
        y2 = y1 + r1 + tg
        y3 = y2 + r2 + tg
        return [
            _slot(1, m, y1, usable_w, r1, PanelRole.ESTABLISHING),
            _slot(2, m, y2, usable_w, r2, PanelRole.MEDIUM),
            _slot(3, m, y3, usable_w, r3, PanelRole.IMPACT),
        ]

    if template_id == "psych_5_montage":
        # 5-panel psychological / memory montage: Row 1 58%/42%, Row 2 staggered 42%/58%,
        # Row 3 full-width emotional breath/impact! Every panel >= 478px wide (zero cramped slivers).
        r1 = int(round((usable_h - 2 * tg) * 0.28))
        r2 = int(round((usable_h - 2 * tg) * 0.36))
        r3 = usable_h - 2 * tg - r1 - r2
        y1 = m
        y2 = y1 + r1 + tg
        y3 = y2 + r2 + tg
        w_wide = int(round((usable_w - cg) * 0.58))
        w_narr = usable_w - cg - w_wide
        if is_rtl:
            r1_a, r1_b = (m + w_narr + cg, w_wide), (m, w_narr)
            r2_a, r2_b = (m + w_wide + cg, w_narr), (m, w_wide)
        else:
            r1_a, r1_b = (m, w_wide), (m + w_wide + cg, w_narr)
            r2_a, r2_b = (m, w_narr), (m + w_narr + cg, w_wide)
        return [
            _slot(1, r1_a[0], y1, r1_a[1], r1, PanelRole.ESTABLISHING),
            _slot(2, r1_b[0], y1, r1_b[1], r1, PanelRole.INSERT),
            _slot(3, r2_a[0], y2, r2_a[1], r2, PanelRole.MEDIUM),
            _slot(4, r2_b[0], y2, r2_b[1], r2, PanelRole.MEDIUM),
            _slot(5, m, y3, usable_w, r3, PanelRole.IMPACT),
        ]

    if template_id == "bridge_3_passage":
        # 3 sweeping full-width widescreen cinematic tiers designed for passage-of-years / time-skip bridges:
        # Tier 1 departing vow -> Tier 2 passage-of-time montage -> Tier 3 arriving era establishing shot!
        r1 = int(round((usable_h - 2 * tg) * 0.30))
        r2 = int(round((usable_h - 2 * tg) * 0.33))
        r3 = usable_h - 2 * tg - r1 - r2
        y1 = m
        y2 = y1 + r1 + tg
        y3 = y2 + r2 + tg
        return [
            _slot(1, m, y1, usable_w, r1, PanelRole.ESTABLISHING),
            _slot(2, m, y2, usable_w, r2, PanelRole.SCENERY),
            _slot(3, m, y3, usable_w, r3, PanelRole.IMPACT),
        ]

    if template_id == "finale_2_spread_impact":
        # 2 grand emotional payoff tiers: 40% prelude buildup + 60% massive hero emotional climax!
        r1 = int(round((usable_h - tg) * 0.40))
        r2 = usable_h - tg - r1
        return [
            _slot(1, m, m, usable_w, r1, PanelRole.MEDIUM),
            _slot(2, m, m + r1 + tg, usable_w, r2, PanelRole.IMPACT),
        ]

    if template_id == "dialogue_6_beat":
        # 6-panel intimate conversational / inner-conflict rhythm grid (3 staggered 2-col tiers, all >= 478px wide)
        r1 = int(round((usable_h - 2 * tg) * 0.32))
        r2 = int(round((usable_h - 2 * tg) * 0.34))
        r3 = usable_h - 2 * tg - r1 - r2
        y1 = m
        y2 = y1 + r1 + tg
        y3 = y2 + r2 + tg
        w_a = int(round((usable_w - cg) * 0.56))
        w_b = usable_w - cg - w_a
        rows_cfg = [(y1, r1, w_a, w_b), (y2, r2, w_b, w_a), (y3, r3, w_a, w_b)]
        roles_seq = [PanelRole.ESTABLISHING, PanelRole.MEDIUM, PanelRole.INSERT, PanelRole.MEDIUM, PanelRole.MEDIUM, PanelRole.IMPACT]
        out_slots: list[Any] = []
        idx_c = 1
        for ry, rh, wl, wr in rows_cfg:
            if is_rtl:
                pair = [(m + wr + cg, wl), (m, wr)]
            else:
                pair = [(m, wl), (m + wl + cg, wr)]
            for px, pw in pair:
                out_slots.append(_slot(idx_c, px, ry, pw, rh, roles_seq[idx_c - 1]))
                idx_c += 1
        return out_slots

    return materialize_template(template_id, style)


def pick_cast_aware_template(
    beat_cast_counts: list[int],
    page_num: int,
    is_cover: bool,
    style: Any,
    *,
    pacing_mode: str = "balanced",
    page_text: str = "",
    prev_template_id: str = "",
    total_pages: int = 0,
    is_last_page: bool = False,
) -> tuple[str, list[Any]]:
    """Choose the best layout template for a page AFTER inspecting cast counts, shock triggers & lyrical Ma pacing.

    - Lyrical mode (`pacing_mode='lyrical'`):
      * First story page -> `lyrical_wide_opener_4p` (34% wordless scenic opener + generous Ma gutter)
      * Final page (when `total_pages >= 5`) -> `full_page_finale_splash_1p` (single emotional splash!)
    - Shock-cut trigger rule (Rule of Contrast): sudden shock/impact cues select `trapezoid_shock_5p` /
      `wedge_reveal_4p` / `diagonal_action_4p` / `diagonal_slash_3p`, NEVER repeating diagonals on consecutive pages!
    - Multi-character beats (`>=3` characters) still receive wide horizontal slots (`width >= 60%`, `ar >= 1.22`).
    """
    from mangaflow.director.templates import PAGE_TEMPLATES

    pm = str(pacing_mode or "balanced").strip().lower()
    count = max(1, len(beat_cast_counts))
    if is_cover and "full_bleed_splash" in PAGE_TEMPLATES:
        tid = "full_bleed_splash"
        return tid, materialize_studio_template(tid, style)

    # Lyrical Pacing Rule 4: Dedicated Full-Page Emotional Finale Splash on final page!
    if pm == "lyrical" and is_last_page and total_pages >= 5:
        return "full_page_finale_splash_1p", materialize_studio_template("full_page_finale_splash_1p", style)

    # Lyrical Pacing Rule 1: Wordless Distant Scenic Opener on Page 1 (or Page 2 if Page 1 is cover)!
    if pm == "lyrical" and page_num == 1 and not is_cover:
        return "lyrical_wide_opener_4p", materialize_studio_template("lyrical_wide_opener_4p", style)

    # Shock-Cut Trigger Rule (with Rule of Contrast: forbid 2 consecutive diagonal pages!)
    has_shock_cue = bool(page_text and (SHOCK_CUT_CUES_RE.search(page_text) or _BATTLE.search(page_text)))
    prev_was_diagonal = str(prev_template_id or "") in DIAGONAL_TEMPLATE_IDS
    if (has_shock_cue or (pm == "action" and page_num % 2 == 0)) and not prev_was_diagonal:
        if count >= 5:
            return "trapezoid_shock_5p", materialize_studio_template("trapezoid_shock_5p", style)
        if count == 4:
            diag_4 = "diagonal_action_4p" if (pm == "action" or page_num % 2 == 0) else "wedge_reveal_4p"
            return diag_4, materialize_studio_template(diag_4, style)
        if count == 3:
            return "diagonal_slash_3p", materialize_studio_template("diagonal_slash_3p", style)

    candidates = [tid for tid, tpl in PAGE_TEMPLATES.items() if tpl.panel_count == count and tid != "full_bleed_splash"]
    extra_by_count = {
        1: ["full_page_finale_splash_1p"],
        2: ["finale_2_spread_impact"],
        3: ["wide_group_3_cinematic", "bridge_3_passage", "diagonal_slash_3p"],
        4: ["wide_crowd_4_asymmetric", "lyrical_wide_opener_4p", "wedge_reveal_4p", "diagonal_action_4p"],
        5: ["psych_5_montage", "trapezoid_shock_5p"],
        6: ["dialogue_6_beat"],
    }
    for etid in extra_by_count.get(count, []):
        if etid not in candidates:
            candidates.append(etid)
    if not candidates:
        candidates = [tid for tid in PAGE_TEMPLATES if tid != "full_bleed_splash"]

    # If NO panel on the page has >= 3 characters, keep diverse page-by-page template variety
    has_crowd_beat = any(c >= 3 for c in beat_cast_counts)
    if not has_crowd_beat:
        base_cands = [
            t
            for t in candidates
            if t not in ("wide_crowd_4_asymmetric", "wide_group_3_cinematic")
            and not (prev_was_diagonal and t in DIAGONAL_TEMPLATE_IDS)
        ] or candidates
        tid = base_cands[(page_num - 1) % len(base_cands)]
        return tid, materialize_studio_template(tid, style)

    cw = float(getattr(style, "page_width", 1240) or 1240)
    m = float(getattr(style, "margin", 44) or 44)
    usable_w = max(200.0, cw - 2.0 * m)

    best_tid = candidates[0]
    best_slots = materialize_studio_template(best_tid, style)
    best_score = -1e9
    for idx_c, tid in enumerate(candidates):
        slots = materialize_studio_template(tid, style)
        if len(slots) != count:
            continue
        score = 0.0
        for b_cast, sl in zip(beat_cast_counts, slots):
            rw, rh = float(sl.rect[2]), float(sl.rect[3])
            w_ratio = rw / usable_w
            ar = rw / max(1.0, rh)
            if b_cast >= 3:
                if w_ratio >= 0.60 and ar >= 1.22:
                    score += 40.0 + (12.0 if w_ratio >= 0.90 else 0.0)
                    # Prefer comfortable vertical height too so short skirts/bodies aren't squished!
                    if rh >= 500:
                        score += 10.0
                else:
                    score -= 70.0
            elif b_cast == 2:
                if w_ratio >= 0.48 and ar >= 0.95:
                    score += 12.0
                elif ar < 0.72:
                    score -= 15.0
            elif b_cast <= 1:
                # Save full-width slots for crowd/climax beats when an intimate portrait/medium fits solo nicely
                if ar <= 1.25:
                    score += 8.0
        # Slight tie-breaker favoring Studio wide-crowd templates on 3+ character pages
        if tid in ("wide_crowd_4_asymmetric", "wide_group_3_cinematic"):
            score += 4.0
        score -= (idx_c * 0.01)
        if score > best_score:
            best_score = score
            best_tid = tid
            best_slots = slots

    return best_tid, best_slots


def _pick_template_for_count(count: int, page_num: int, is_cover: bool) -> str:
    from mangaflow.director.templates import PAGE_TEMPLATES

    if is_cover and "full_bleed_splash" in PAGE_TEMPLATES:
        return "full_bleed_splash"
    candidates = [tid for tid, tpl in PAGE_TEMPLATES.items() if tpl.panel_count == count and tid != "full_bleed_splash"]
    if not candidates:
        candidates = [tid for tid in PAGE_TEMPLATES if tid != "full_bleed_splash"]
    return candidates[(page_num - 1) % len(candidates)]


def _build_costume_anchors_clause(char_objs: list[Any], role: str) -> str:
    """Compile concise costume-cut & silhouette anchors so multi-character prompts never drop short skirts or gear."""
    if not char_objs or role in ("scenery", "insert"):
        return ""
    parts: list[str] = []
    needs_knee_up = False
    has_holo_tech = False
    for ch in char_objs[:3]:
        slots = getattr(ch, "slots", None)
        if slots is None and isinstance(ch, dict):
            slots = ch.get("slots")
        if slots is None:
            continue
        get_s = (lambda k: slots.get(k, "")) if isinstance(slots, dict) else (lambda k: getattr(slots, k, "") or "")
        cname = str(getattr(ch, "name", "") if not isinstance(ch, dict) else ch.get("name", "")).strip()
        anchor = str(get_s("signature_anchor") or "").strip()
        upper = str(get_s("upper") or "").strip()
        lower = str(get_s("lower") or "").strip()
        all_slot_txt = f"{anchor} {upper} {lower}"
        if re.search(r"短裙|超短裙|mini[\s-]*skirt|short\s+skirt|过膝|thigh[\s-]*high|膝关节", all_slot_txt, re.I):
            needs_knee_up = True
        if re.search(r"全息|霓虹|珠光|高光泽|纳米|holographic|translucent|pearlescent", all_slot_txt, re.I):
            has_holo_tech = True
        brief_bits = [b for b in (anchor[:90], lower[:70] if (len(char_objs) >= 2 and lower) else "") if b]
        if cname and brief_bits:
            parts.append(f"{cname} ({'; '.join(brief_bits)})")
    if not parts:
        return ""
    framing_hint = " Three-quarter knee-up framing so full outfits and short skirt silhouettes stay clearly visible." if (needs_knee_up and role in ("medium", "full", "establishing", "impact")) else ""
    holo_hint = " Preserve crystal-clear translucent glowing holographic optics and pearlescent sheen on futuristic android elements." if has_holo_tech else ""
    sleeve_lock = build_wardrobe_sleeve_lock_clause(list(char_objs[:3])) if role != "closeup" else ""
    return f" Character costume locks: {' | '.join(parts)}.{framing_hint}{holo_hint}{sleeve_lock}"


_BATTLE = re.compile(r"开战|激战|战斗|冲锋|挥剑|拔剑|斩杀|劈|出拳|反击|厮杀|爆炸|巨龙|魔王|怪物|boss|battle|attack", re.I)
_WORLDS = {
    "wuxia": (r"武侠|古风|仙侠|修仙|修真|仙剑|古装|轻功|内力|江湖|门派|帮派|剑客|御剑|武林|侠女|侠客|长安|女侠|飞剑|剑气|剑仙|灵力|客栈|武功|师门|道袍|长袍|武当|少林|wuxia|xianxia",
              "ancient Chinese wuxia, misty mountains, timber pavilions and curved tiled eaves",
              "layered hanfu robes, silk sash and tied hair, a sheathed sword"),
    "fantasy": (r"西幻|魔幻|魔法|魔杖|法师|骑士|精灵|兽人|恶魔|地牢|地下城|巨龙|魔王|魔兽|城堡|圣骑|骷髅|巫师|魔族|魔神|魔龙|dragon|dungeon|fantasy",
                "western fantasy, medieval stone fortress and vaulted dungeon arches lit by torches",
                "engraved plate armor, travel cloak and leather gauntlets"),
    "cyber": (r"赛博|义体|全息|芯片|电路|机器人|机甲|太空|飞船|星舰|仿生|量子|科幻|人工智能|cyberpunk|android",
              "science fiction cyberpunk city, layered infrastructure, luminous circuitry and reflected light",
              "technical utility layers and precise mechanical fittings"),
    "mystery": (r"凶手|尸体|线索|犯罪|案发|侦探|刑警|推理|悬疑|证据|密室|谋杀|法医|detective",
                "detective mystery, crime scene, scattered evidence and hard shadows across a doorway",
                "plain investigative clothing and examination gloves"),
    "office": (r"办公室|上班|公司|职场|写字楼|加班|会议室|经理|同事|工位|office",
               "modern city office, shared workstations and glass meeting room", "business shirt and tailored trousers"),
    "campus": (r"校园|学校|大学|教室|同学|学生|学院|上课|课堂|教授|校门|图书馆|食堂|教学楼|classroom|library|campus|university",
               "university campus, classroom windows and tree lined paths", "casual student hoodie and backpack"),
    "dorm": (r"宿舍|寝室|室友|舍友|床铺|上下铺|双层床|dorm",
             "university campus dormitory, bunk beds, shared study desks and laptops", "casual cotton student clothes"),
    "court": (r"篮球场|球场|操场|篮球|足球|球赛|体育馆|球馆|basketball",
              "campus sports court, painted boundary lines and spectator benches", "sports jersey and sneakers"),
    "home": (r"家里|客厅|卧室|厨房|沙发|公寓|home|bedroom|living room", "lived-in home interior with domestic furniture", "relaxed everyday clothes"),
    "game": (r"网游|副本|玩家|服务器|打怪|新手村|游戏中|游戏里|boss|online game|mmorpg",
             "fantasy MMORPG adventure, fortified town and wilderness", "adventurer armor and travel boots"),
    "neutral": (r"(?!)", "layered surroundings with natural spatial depth", "simple everyday clothing"),
}
_WORLD_CUES = {key: re.compile(entry[0], re.I) for key, entry in _WORLDS.items()}
_ENTER = re.compile(r"进入游戏|登陆游戏|登录游戏|上线|戴上.{0,4}头盔|游戏(?:中|里|世界)|虚拟世界|传送到|副本|打怪|boss|log in", re.I)
_EXIT = re.compile(r"下线|退出游戏|离开游戏|摘下.{0,5}头盔|回到现实|现实(?:中|世界)|关掉电脑|log out", re.I)
_MEMORY = re.compile(r"回忆|想起|记忆中|当年|多年前|小时候|童年|flashback", re.I)
_PRESENT = re.compile(r"回过神|回到现在|回到现实|从回忆|眼前一亮|醒来|present day", re.I)
_ANGLES = (
    "elevated wide view, subjects small against the horizon",
    "eye-level over the shoulder, listener in the right foreground",
    "tight reverse angle on the left profile and eyes",
    "ground-level side view, full silhouette crossing the frame",
    "oblique overhead view focused on hands and a key object",
    "low-angle foreshortening, movement toward the foreground",
)


class _VisualWorld:
    """Track the active setting separately from the novel's global genre priors."""

    def __init__(self, text: str):
        scores = {key: len(rx.findall(text)) for key, rx in _WORLD_CUES.items()}

        def primary(keys: tuple[str, ...], default: str) -> str:
            key = max(keys, key=scores.get)
            return key if scores[key] else default

        self.reality = primary(("dorm", "court", "campus", "office", "cyber", "mystery", "home"), "neutral")
        self.game = primary(("wuxia", "fantasy"), "game")
        self.current = primary(tuple(_WORLDS), "neutral")
        if self.current == "game":
            self.current = self.game
        self.memory: str | None = None
        self.outfits: dict[str, str] = {}

    def advance(self, beat: str) -> tuple[str, bool]:
        if self.memory is not None and _PRESENT.search(beat):
            self.current, self.memory = self.memory, None
        elif self.memory is None and _MEMORY.search(beat):
            self.memory = self.current
        # The last explicit transition wins, e.g. a student putting on a headset
        # in a dorm versus an avatar logging out after the fight.
        signals = [(m.start(), key) for key, rx in _WORLD_CUES.items() for m in rx.finditer(beat)]
        signals.extend((m.start(), "enter") for m in _ENTER.finditer(beat))
        signals.extend((m.start(), "exit") for m in _EXIT.finditer(beat))
        for _, key in sorted(signals, key=lambda x: x[0]):
            if key in ("wuxia", "fantasy"):
                self.game = self.current = key
            elif key in ("enter", "game"):
                self.current = self.game
            elif key == "exit":
                self.current = self.reality
            else:
                self.current = key
                if self.memory is None:
                    self.reality = key
        if self.current in _AVATAR_WORLDS:
            costume = _avatar_costume(beat, self.current)
            if costume:
                self.outfits[self.current] = costume
        return self.current, self.memory is not None


_AVATAR_WORLDS = {"wuxia", "fantasy", "game"}
_INTERIOR_PROPS = {
    "dorm": "bunk beds and desks", "office": "desks and glass partitions",
    "home": "domestic furniture and a doorway", "campus": "classroom desks and windows",
}
_DIALOGUE_POSES = (
    "leaning forward slightly, eyebrows lifted in curiosity",
    "tilting the head to listen, arms relaxed at the sides",
    "shifting weight to one hip, arms loosely folded",
    "drawing a breath, one hand resting at the collar",
    "glancing aside with a faint skeptical smile",
    "nodding thoughtfully, hands clasped in the lap",
    "straightening the shoulders, lips parting in surprise",
    "looking back over one shoulder, pausing mid-step",
)


def _is_interior(world: str, beat: str) -> bool:
    return world in _INTERIOR_PROPS and not re.search(r"操场|校门|操坪|校园小路|室外|露天|屋顶|天台|走出|outdoors", beat, re.I)


def _scene_camera(world: str, beat: str, angle: str) -> str:
    if _is_interior(world, beat) and (not angle or re.search(r"horizon|outdoor|panorama|skyline|open.air|rooftop", angle, re.I)):
        return f"wide interior corner view showing ceiling, walls, {_INTERIOR_PROPS[world]}"
    return angle


def _avatar_costume(beat: str, world: str) -> str:
    match = re.search(r"([红白黑])(?:色的?|身)?(?:长袍|衣|袍|斗篷|铠甲|战甲|甲|裙|劲装)", beat)
    color = {"红": "red", "白": "white", "黑": "black"}[match[1]] if match else ""
    if re.search(r"铠甲|战甲|盔甲|[黑白红]甲", beat):
        return f"{color} battle armor and fitted gauntlets".strip()
    if color:
        return f"{color} hanfu robes and silk sash" if world == "wuxia" else f"{color} adventurer cloak and leather boots"
    return ""


def _gesture(beat: str, role: str, index: int = 0, previous: str = "") -> str:
    """Alternate the staging of repeated explicit actions, then rotate conversation poses."""
    for pattern, primary, alternate in (
        (r"骑.{0,5}马|策马|上马|马背|奔马|纵马|驾马", "riding a horse, gripping the reins", "leaning low in the saddle of a galloping horse"),
        (r"(?:扔|抛|掷|丢|砸).{0,8}(?:枕头|抱枕)|(?:枕头|抱枕).{0,8}(?:扔|抛|掷|丢|砸)", "throwing a pillow across the room", "a pillow flying from outstretched fingers"),
        (r"枕头|抱枕", "hugging a pillow to the chest", "resting the cheek against a pillow"),
        (r"敲.{0,4}键盘|打字|键入", "typing on a keyboard with both hands", "fingers tapping the keyboard rapidly"),
        (r"盯.{0,5}屏|看.{0,5}屏幕|显示器", "eyes fixed on the computer screen", "leaning closer to study the screen"),
        (r"托腮|托.{0,3}下巴", "resting chin on one palm", "cheek propped on knuckles"),
        (r"倚.{0,3}栏|靠.{0,3}栏", "leaning against the railing", "forearms resting on the railing"),
        (r"回头|回眸|转身", "turning with a startled backward glance", "pivoting on one foot to look back"),
        (r"低头|垂首|垂眸", "bowing the head with downcast eyes", "lowering the gaze, chin tucked in"),
        (r"挥剑|拔剑|舞剑|出剑|挥.{0,2}刀|劈|斩", "sword sweeping in a decisive arc", "twisting into a slashing sword stroke"),
        (r"持刀|握刀|提刀|拔刀|持剑|握剑|提剑", "holding a drawn blade in a guarded stance", "raising a blade in a two-handed grip"),
        (r"boss|巨龙|魔王|怪物", "party facing a towering boss in battle, tense defensive stances", "dodging a towering boss attack"),
        (r"魔法|施法|法术", "casting a spell with outstretched hands", "gathering magic between cupped palms"),
        (_BATTLE.pattern, "lunging into combat, clenched fists", "bracing for impact, knees bent"),
        (r"投篮|运球|篮球", "driving the ball forward, athletic footwork", "springing toward the basket"),
        (r"键盘|鼠标|电脑", "leaning toward the computer, hand on mouse", "sitting upright at the keyboard"),
        (r"奔|跑|追赶", "running forward, hair trailing behind", "striding at full speed"),
        (r"哭|泪|悲|难过", "trembling lips and tearful eyes", "wiping away a tear"),
        (r"怒|气愤", "furrowed brow and clenched jaw", "shoulders tense, fists clenched"),
        (r"笑|喜悦", "relaxed shoulders and a small genuine smile", "smiling with eyes half closed"),
    ):
        if re.search(pattern, beat, re.I):
            return alternate if previous == primary else primary
    if role == "insert" and not previous.startswith("a telling detail"):
        return "a telling detail in sharp focus"
    pose = _DIALOGUE_POSES[index % len(_DIALOGUE_POSES)]
    return _DIALOGUE_POSES[(index + 1) % len(_DIALOGUE_POSES)] if pose == previous else pose


def _is_shout(dialogue: str) -> bool:
    # Decide from the actual excerpt, excluding punctuation in omitted sentences.
    return bool(re.search(r"[!！][!！?？]*[」』”]*$", dialogue.strip()))


def _translate_scene_to_visual_prompt(
    snippet: str,
    role: str,
    char_names: list[str],
    is_monochrome: bool,
    *,
    continuity_hint: str = "",
    char_objs: list[Any] | None = None,
    scene_env_lock: str = "",
    world: str = "",
    flashback: bool = False,
    camera: str = "",
    pose: str = "",
    outfit: str = "",
) -> tuple[str, str]:
    from mangaflow.director.prompt_compiler import lock_visual_prompt, visual_english, _strip_weapons_and_clothing_from_anchor

    snippet_clean = re.sub(r"\s+", " ", snippet).strip()
    if not world:
        world, flashback = _VisualWorld(snippet).advance(snippet)
    _, environment, wardrobe = _WORLDS[world]
    indoor = _is_interior(world, snippet_clean)
    camera = _scene_camera(world, snippet_clean, camera)
    if indoor:
        if world == "campus":
            environment = "university campus classroom or library, desks and tall windows"
        environment = f"enclosed interior with ceiling and walls, {environment}"
    if world in _AVATAR_WORLDS:
        wardrobe = _avatar_costume(snippet_clean, world) or outfit or wardrobe
        if "刀" in snippet_clean or "剑" in snippet_clean or "魔杖" in snippet_clean:
            weapon = "curved saber" if "刀" in snippet_clean else "magic staff" if "魔杖" in snippet_clean else "sword"
            wardrobe = wardrobe.removesuffix(", a sheathed sword") + ", " + weapon
    if any(w in snippet_clean for w in ("夜", "暗", "月", "黑", "灯", "night", "dark", "moon")):
        nat_mood, dan_mood = ("nighttime dramatic rim lighting, atmospheric shadows", "night, moonlight, dramatic_lighting")
    elif any(w in snippet_clean for w in ("雨", "泪", "哭", "湿", "rain", "tears")):
        nat_mood, dan_mood = ("melancholic rainy atmosphere, glistening reflections", "rain, emotional, dramatic_shadows")
    elif any(w in snippet_clean for w in ("笑", "阳光", "暖", "花", "晴", "sun", "smile", "warm")):
        nat_mood, dan_mood = ("bright sunlit atmosphere, soft airy highlights", "day, sunlight, warm_lighting")
    elif any(w in snippet_clean for w in ("战", "剑", "拳", "冲", "爆", "血", "fight", "battle", "sword")):
        nat_mood, dan_mood = ("high-tension dynamic action perspective, kinetic speed lines", "action, dynamic_pose, motion_lines, intense")
    else:
        nat_mood, dan_mood = ("cinematic editorial manga composition, crisp depth of field", "cinematic_composition, detailed_background")

    role_desc = {
        "cover": "wordless standalone illustration, faces in the middle third, leave the upper and lower fifth empty",
        "establishing": "wide cinematic establishing shot of the environment and characters",
        "full": "full-body manga shot showing posture, spatial relationship, and surroundings",
        "medium": "waist-up medium shot capturing expressive gesture and conversation",
        "closeup": "expressive close-up focusing on eyes, emotion, and fine hair strands",
        "impact": "dramatic low-angle climax shot with intense kinetic impact and depth",
        "insert": "focused insert detail shot",
        "scenery": "atmospheric environmental scenery shot without foreground characters",
    }.get(role, "medium manga shot")

    dan_role = {
        "cover": "upper_body, dramatic_angle, dynamic_composition",
        "establishing": "wide_shot, scenery, architectural_background",
        "full": "full_body, standing, dynamic_pose",
        "medium": "upper_body, cowboy_shot, expressive",
        "closeup": "close-up, portrait, expressive_eyes, detailed_face",
        "impact": "from_below, dutch_angle, dynamic_action, intense_expression",
        "insert": "close-up, detail_shot",
        "scenery": "no_humans, scenery, wide_shot",
    }.get(role, "upper_body")

    gesture = pose or _gesture(snippet_clean, role)
    if role == "scenery":
        gesture, wardrobe = ("quiet empty room and architectural detail" if indoor else "unoccupied landscape and atmospheric depth"), ""
    if flashback:
        environment = f"flashback, diffused memory light, soft edges, {environment}"
    if world in ("wuxia", "fantasy", "game") and _ENTER.search(snippet_clean):
        environment = f"immersive MMORPG game world, {environment}"
    env_anchor = (
        f"Continuous scene & lighting anchor: {scene_env_lock.strip()}."
        if (world in ("cyber", "neutral") and scene_env_lock and scene_env_lock.strip())
        else ""
    )
    gaze = ("Three-quarter conversational blocking, facing each other across the scene."
            if len(char_names) >= 2 and role not in ("cover", "scenery", "insert") else "")
    traits, genders = [], []
    for idx, char in enumerate((char_objs or [])[:3], 1):
        data = char if isinstance(char, dict) else char.model_dump(mode="json")
        slots = data.get("slots") or {}
        gender = data.get("gender_tag", "1other")
        genders.append(gender)
        head = visual_english(slots.get("head") or "")
        if world in _AVATAR_WORLDS:
            head = _strip_weapons_and_clothing_from_anchor(head)
        gender_label = {"1girl": "female", "1boy": "male"}.get(gender, "person")
        traits.append(f"Subject {idx}, {gender_label}, {head}")
    if role in ("scenery", "insert"):
        traits = []
    # Names and raw beats are deliberately never interpolated. Costume details are
    # limited to the active world, so a real-world uniform cannot follow an avatar,
    # while real-world dorm/campus scenes lock canonical per-character `real_world` wardrobe across pages!
    anchors = ""
    if world in ("neutral", "cyber", "home", "office"):
        anchors = visual_english(_build_costume_anchors_clause(list(char_objs or []), role))
    elif world in ("dorm", "campus") and char_objs and role not in ("scenery", "insert"):
        rw_outfits: list[str] = []
        for ch in list(char_objs)[:2]:
            sv = ch.get("state_variants") if isinstance(ch, dict) else getattr(ch, "state_variants", None)
            if isinstance(sv, dict) and sv.get("real_world"):
                rw_outfits.append(visual_english(str(sv["real_world"])))
        if rw_outfits:
            wardrobe = "; ".join(dict.fromkeys(rw_outfits))
    hints = "" if world in _AVATAR_WORLDS else visual_english(continuity_hint)
    if world in _AVATAR_WORLDS:
        wardrobe = re.sub(r"\b(?:school\s+uniform|navy\s+blazer|cardigan|schoolgirl|student\s+hoodie|backpack)\b", "", wardrobe, flags=re.I).strip(" ,")
    for name in char_names:
        if name and name.isascii():
            anchors = anchors.replace(name, "subject")
            hints = hints.replace(name, "subject")
    cast = ", ".join(f"{genders.count(t)}{t[1:]}" for t in dict.fromkeys(genders) if t in ("1girl", "1boy"))
    if role == "scenery":
        cast = "no humans"
    nat_core = ". ".join(filter(None, [role_desc, camera, environment, wardrobe, *traits, gesture, gaze, anchors, hints, nat_mood]))
    nat_locked = lock_visual_prompt(nat_core, "", is_monochrome)[0]
    if env_anchor:
        nat_locked = f"{env_anchor} {nat_locked}"
    dan = ", ".join(filter(None, [cast, dan_role, camera, environment, wardrobe, gesture, dan_mood, "clean_lineart"]))
    return nat_locked, lock_visual_prompt(dan, "", is_monochrome)[0]


def compile_studio_panels(manifest: Any, pages: list[Any], *, planned: bool = False) -> None:
    """Keep an immutable visual tag source for repeatable Step 4 compilation."""
    from mangaflow.director.prompt_compiler import compile_panel_prompts, visual_english

    tags = manifest.metadata.setdefault("studio_visual_tags", {})
    for page in pages:
        for panel in page.panels:
            if not planned:
                # Never use prose or the label of an imported panel as a fallback prompt.
                action = visual_english(panel.action_and_expression)
                if not action or panel.role.value == "cover":
                    cast = [c for c in manifest.characters if c.id in panel.character_ids]
                    world = _VisualWorld(manifest.source_story or panel.beat_summary)
                    action, panel.prompt_danbooru = _translate_scene_to_visual_prompt(
                        panel.beat_summary, panel.role.value, [c.name for c in cast],
                        (page.color_mode_override or manifest.style.color_mode).value == "monochrome",
                        char_objs=cast, world=world.advance(panel.beat_summary)[0],
                    )
                panel.action_and_expression = action
            # Strip any stray dorm/bunk tokens from source fields on wuxia/game panels BEFORE compiling
            # so `compile_panel_prompts(panel, manifest)` stays 100% idempotent on Step 4 recompile
            # (realm-isolation negative suffixes are injected inside `compile_panel_prompts`).
            loc_by_id = {l.id: l for l in (manifest.locations or [])}
            p_loc = loc_by_id.get(panel.location_id or "")
            p_loc_name = str(p_loc.name if p_loc is not None else "")
            is_game_panel = any(k in p_loc_name for k in ("忘情岛", "江湖", "武侠", "古风", "网游")) or "wuxia" in (panel.action_and_expression or "").lower()
            if is_game_panel:
                for attr in ("action_and_expression", "prompt_danbooru"):
                    val = str(getattr(panel, attr) or "")
                    val = re.sub(
                        r",?\s*(?:university\s+(?:campus\s+)?dormitory|bunk\s+beds?|shared\s+(?:study\s+)?desks?(?:\s+and\s+laptops?)?|computer\s+(?:monitor|desk)|student\s+chair)",
                        "",
                        val,
                        flags=re.I,
                    )
                    setattr(panel, attr, re.sub(r"\s{2,}", " ", val).strip(" ,"))
            tags[panel.id] = visual_english(panel.prompt_danbooru or panel.action_and_expression)
            panel.prompt_natural, panel.prompt_danbooru, panel.negative_prompt = compile_panel_prompts(panel, manifest)


def build_offline_novel_manifest(
    *,
    project_id: str,
    title: str,
    story_text: str,
    style_preset: str,
    style_overrides: dict[str, Any] | None = None,
    pages_count: int = 3,
    existing: Any = None,
    append: bool = False,
    include_cover: bool = False,
    cover_full_color: bool = False,
    pacing_mode: str = "balanced",
    language: str = "zh",
    work_dir: Path,
) -> Any:
    """Create a complete, compiled `ProjectManifest` from raw novel text without any LLM call."""
    from mangaflow.core.models import (
        BubbleKind,
        CharacterBible,
        CharacterLayeredSlots,
        ColorMode,
        LocationBible,
        PageSpec,
        PanelRole,
        PanelSpec,
        ProjectManifest,
        TextOverlay,
    )
    from mangaflow.core.styles import build_style_spec
    style = existing.style if existing else build_style_spec(style_preset, style_overrides or {})
    is_mono = style.color_mode == ColorMode.MONOCHROME
    raw_story = story_text.strip()
    clean_story = clean_web_novel_text(raw_story) or f"{title} 的开篇故事。"

    pages_count = max(1, min(20, int(pages_count)))
    story_pages = max(1, pages_count - int(include_cover))

    # Sequential Chapter-1 Opening Adaptation: when a full multi-chapter novel (> max(3600, story_pages*1200) chars,
    # e.g. 120KB novel text) is fed into a 2-4 page adaptation, NEVER crush 25 chapters into 2 pages (which causes
    # disconnected late-novel quotes & 6-character panel crowding). Respect raw chapter boundaries first so a short
    # Chapter 1 doesn't spill into Chapter 2/20, and cap long chapters cleanly (~650 chars/page) while recording
    # `cursor_char_offset` so "Continue Next Pages" picks up seamlessly at the next sentence!
    novel_is_long_book = len(clean_story) > max(3600, story_pages * 1200)
    target_chars = max(1400, story_pages * 650)
    min_chapter_chars = max(450, story_pages * 220)
    opening_scope = clean_story
    if novel_is_long_book:
        chap_matches = list(
            re.finditer(
                r"(?im)^\s*(?:第[零〇一二三四五六七八九十百千\d]+[章回卷节]|chapter\s+\d+\b)",
                raw_story,
            )
        )
        if len(chap_matches) >= 2:
            for cm in chap_matches[1:]:
                prefix_clean = clean_web_novel_text(raw_story[: cm.start()])
                if len(prefix_clean) >= min_chapter_chars:
                    opening_scope = prefix_clean
                    break

    all_beats = _story_beats(opening_scope, title)
    consumed_chars = len(opening_scope)
    if novel_is_long_book and len(all_beats) > story_pages * 6 and len(opening_scope) > target_chars:
        seq_beats: list[str] = []
        acc = 0
        for b in all_beats:
            seq_beats.append(b)
            acc += len(b)
            if acc >= target_chars and len(seq_beats) >= story_pages * 4:
                break
        beats = seq_beats
        consumed_chars = acc
    else:
        beats = all_beats

    visual_story = "\n".join(beats)
    # Extract characters & locations from the adapted opening scope (or full short excerpt)
    cast_scope_text = visual_story if novel_is_long_book else clean_story
    raw_names = [] if existing and existing.characters else (_extract_character_names(cast_scope_text) or ["主角"])
    names: list[str] = []
    for raw_name in raw_names:
        canonical = _canonical_character_name(raw_name)
        if canonical and canonical not in names:
            names.append(canonical)
    characters: list[CharacterBible] = list(existing.characters) if existing else []
    for idx, cname in enumerate(names):
        g = infer_character_gender_tag(cname, cast_scope_text, idx)
        visual = infer_character_visual_slots(cname, cast_scope_text, g, idx=idx)
        characters.append(
            CharacterBible(
                id=f"char_{idx + 1}",
                name=cname,
                aliases=_character_aliases(cname),
                role_summary=f"Story character {cname}",
                gender_tag=g,
                slots=CharacterLayeredSlots(
                    head=visual["head"],
                    upper=visual["upper"],
                    lower=visual["lower"],
                    signature_anchor=visual["signature_anchor"],
                    monochrome_translation="deep black ink hair with sharp highlights, mid-tone screentone clothing" if is_mono else "",
                    canonical_palette="dark ink-black hair, crisp white inner shirt, deep navy outer jacket" if not is_mono else "",
                ),
                state_variants=visual.get("state_variants", {}),
            )
        )

    locations = list(existing.locations) if existing and existing.locations else [
        LocationBible(**d) for d in infer_locations_from_story(visual_story, title, is_mono)
    ]
    loc_dicts = [loc.model_dump(mode="json") for loc in locations]
    tracker = ContinuityTracker(build_character_lexicon(characters), loc_dicts)
    pages: list[PageSpec] = []
    prior = sorted(existing.pages, key=lambda pg: pg.page) if existing and append else []
    offset = prior[-1].page if prior else 0
    context = (existing.source_story + "\n" if existing else "") + visual_story
    world_state = _VisualWorld(context)
    prev_world = ""
    prev_pose = ""
    pose_index = 0
    for old_page in prior:
        for old in old_page.panels:
            tracker.active_location_id = old.location_id
            tracker.resolve_panel_cast_and_state(
                old.beat_summary, speakers=[t.speaker for t in old.texts if t.speaker],
                is_scenery=old.role == PanelRole.SCENERY,
            )
            prev_world, _ = world_state.advance(old.beat_summary)
            prev_pose = _gesture(old.beat_summary, old.role.value, pose_index, prev_pose)
            pose_index += 1

    eff_pacing = str(pacing_mode or "balanced").strip().lower()
    if eff_pacing not in ("balanced", "lyrical", "action"):
        eff_pacing = "balanced"
    prev_panel_loc_id = tracker.active_location_id
    prev_panel_cast = set(tracker.recent_char_ids)
    prev_template_id = prior[-1].template_id if prior else ""
    prev_page_loc_id = prior[-1].location_id if prior else None
    prev_page_world = ""
    prev_panel_count = len(prior[-1].panels) if prior else 0
    used_hooks: set[str] = {str(p.page_turn_hook) for p in prior if getattr(p, "page_turn_hook", "")}
    for local_page in range(1, pages_count + 1):
        pg_num = offset + local_page
        is_cover = include_cover and local_page == 1
        first_story_pg = offset + 1 + int(include_cover)
        is_last_story_pg = local_page == pages_count and not is_cover
        if is_cover:
            page_chunk, panel_count = beats[0][:300], 1
        else:
            story_idx = pg_num - first_story_pg
            lo = math.ceil(story_idx * len(beats) / story_pages)
            hi = math.ceil((story_idx + 1) * len(beats) / story_pages)
            page_chunk = clean_web_novel_text("\n".join(beats[lo:hi]))
            intensity = len(_BATTLE.findall(page_chunk)) + len(SHOCK_CUT_CUES_RE.findall(page_chunk))
            if eff_pacing == "lyrical" and is_last_story_pg and story_pages >= 5:
                panel_count = 1
            elif eff_pacing == "lyrical" and pg_num == first_story_pg:
                panel_count = 4
            elif eff_pacing == "lyrical" and story_pages >= 3:
                # Alternate breathing room (3-panel scenic/emotional beat) and richer dialogue/climax (5 or 4 panels)
                if story_idx % 2 == 1 and intensity < 2:
                    panel_count = 3
                elif is_last_story_pg or intensity >= 2 or len(page_chunk) > 260:
                    panel_count = 5 if prev_panel_count != 5 else 4
                else:
                    panel_count = 4 if prev_panel_count != 4 else 3
            elif intensity >= 3 or (intensity and len(page_chunk) > 200):
                panel_count = 5
            elif intensity or len(page_chunk) > 160 or hi - lo >= 4 or eff_pacing == "action":
                panel_count = 4
            else:
                panel_count = 3
        prev_panel_count = panel_count

        page_loc_id = tracker.resolve_location(page_chunk)
        segments = _split_chunk_by_sentences(page_chunk, panel_count)
        pre_beats: list[tuple[str, str, str | None, list[str], dict[str, str], str]] = []
        page_world_before = world_state.current
        page_worlds: list[str] = []
        for p_idx in range(panel_count):
            seg = segments[p_idx]
            role_str = _guess_shot_role(p_idx, panel_count, is_cover, seg)
            if not is_cover and p_idx == panel_count - 1 and intensity:
                role_str = "impact"
            if eff_pacing == "lyrical" and pg_num == first_story_pg and p_idx == 0:
                role_str = "establishing"
            elif eff_pacing == "lyrical" and is_last_story_pg and panel_count == 1:
                role_str = "impact"
            pnl_loc_id = tracker.resolve_location(seg, fallback_loc_id=page_loc_id)
            present_chars, panel_states, cont_hint = tracker.resolve_panel_cast_and_state(
                seg,
                is_scenery=(role_str == "scenery"),
            )
            pre_beats.append((seg, role_str, pnl_loc_id, present_chars, panel_states, cont_hint))

        tpl_id, slots = pick_cast_aware_template(
            [len(b[3]) for b in pre_beats],
            pg_num if not (eff_pacing == "lyrical" and pg_num == first_story_pg) else 1,
            is_cover,
            style,
            pacing_mode=eff_pacing,
            page_text=page_chunk,
            prev_template_id=prev_template_id,
            total_pages=story_pages,
            is_last_page=is_last_story_pg,
        )
        prev_template_id = tpl_id
        n_panels = len(slots)
        panels: list[PanelSpec] = []

        # Lyrical Ma breather slot: keep <=75% of panels texted on lyrical pages
        lyrical_silent_idx: int | None = None
        if eff_pacing == "lyrical" and not is_cover and n_panels >= 3:
            if pg_num == first_story_pg:
                lyrical_silent_idx = 0
            elif pg_num % 2 == 0 or EMOTIONAL_BREATH_CUES_RE.search(page_chunk):
                lyrical_silent_idx = max(0, min(n_panels - 2, 2 if n_panels >= 4 else 1))

        for p_idx, slot in enumerate(slots):
            seg, role_str, pnl_loc_id, present_chars, panel_states, cont_hint = (
                pre_beats[p_idx] if p_idx < len(pre_beats) else pre_beats[-1]
            )
            is_lyrical_opener = bool(eff_pacing == "lyrical" and pg_num == first_story_pg and p_idx == 0)
            is_lyrical_finale = bool(eff_pacing == "lyrical" and tpl_id == "full_page_finale_splash_1p")
            is_lyrical_ma_breath = bool(lyrical_silent_idx is not None and p_idx == lyrical_silent_idx and not is_lyrical_finale)
            try:
                role = PanelRole(role_str)
            except Exception:
                role = slot.suggested_role
            if is_lyrical_ma_breath and not is_lyrical_opener:
                role = PanelRole.SCENERY if p_idx % 2 == 0 else PanelRole.INSERT

            gen_w, gen_h = slot.gen_size
            ar = slot.aspect_ratio

            present_char_objs = [c for c in characters if c.id in present_chars]
            present_names = [c.name for c in present_char_objs]
            loc_obj = next((l for l in locations if l.id == pnl_loc_id), None)
            env_lock_str = (
                f"{loc_obj.name}: {loc_obj.lighting}; {loc_obj.architecture_and_props}"
                if (loc_obj is not None and prev_panel_loc_id == pnl_loc_id)
                else ""
            )
            world, flashback = world_state.advance(seg)
            page_worlds.append(world)
            # Only override `pnl_loc_id` on cross-realm mismatches (real-world dorm/campus/home <-> wuxia/game world),
            # never clobbering distinct same-realm locations resolved by `tracker.resolve_location` (e.g. train/counter/workshop)!
            cur_name = ""
            if locations:
                cur_loc_obj = next((l for l in locations if l.id == pnl_loc_id), None)
                cur_name = cur_loc_obj.name if cur_loc_obj is not None else ""
                real_world_kws = ("宿舍", "校园", "大学", "公寓", "客厅", "办公")
                game_world_kws = ("忘情岛", "江湖", "武侠", "古风", "网游", "桥", "遗迹")
                target_kws: tuple[str, ...] = ()
                if world in ("wuxia", "game", "fantasy") and (not cur_name or any(k in cur_name for k in real_world_kws)):
                    target_kws = game_world_kws
                elif world in ("dorm", "campus", "home", "office") and any(k in cur_name for k in game_world_kws):
                    target_kws = real_world_kws
                if target_kws:
                    matched_loc = next((l for l in locations if any(kw in l.name for kw in target_kws)), None)
                    if matched_loc is not None:
                        pnl_loc_id = matched_loc.id
                        loc_obj = matched_loc
                        cur_name = matched_loc.name
                        env_lock_str = (
                            f"{loc_obj.name}: {loc_obj.lighting}; {loc_obj.architecture_and_props}"
                            if prev_panel_loc_id == pnl_loc_id
                            else ""
                        )

            # Keep speaker attribution aware of the full cast (including remote online senders) while
            # isolating the VISUAL cast (`present_chars`) so online-only game characters are never drawn
            # physically standing inside a girls' dorm room!
            dialogue_speaker_names = list(dict.fromkeys([*present_names, *(c.name for c in characters)]))
            online_chat_beat = bool(
                re.search(r"消息|发过来|发来|回过去|回消息|上游戏|游戏里|电脑里|屏幕上|对话框|发了个笑脸|网游|世界频道|打字|键盘|八卦", seg)
            )
            in_dorm_or_home = world in ("dorm", "home") or any(k in cur_name for k in ("宿舍", "寝室"))
            if in_dorm_or_home and online_chat_beat and present_char_objs:
                remote_ids: set[str] = set()
                for c_obj in present_char_objs:
                    cname_variants = [c_obj.name, *(c_obj.aliases or [])]
                    is_remote_sender = any(
                        re.search(re.escape(v) + r"(?:发过来|发来|发消息|在电脑里|继续八卦|[:：])", seg)
                        or re.search(r"(?:电脑里|游戏里的|老公|前夫|和|跟|听说)" + re.escape(v), seg)
                        for v in cname_variants
                        if v
                    )
                    # Also keep male game-only characters out of a girls' dorm room during online game chat
                    if is_remote_sender or ("宿舍" in cur_name and c_obj.gender_tag == "1boy" and any(cc.gender_tag == "1girl" for cc in characters)):
                        remote_ids.add(c_obj.id)
                local_objs = [c for c in present_char_objs if c.id not in remote_ids]
                if not local_objs:
                    # Fall back to the physically present protagonist (female lead in girls' dorm, else first char)
                    local_fallback = next((c for c in characters if c.id not in remote_ids and ("宿舍" not in cur_name or c.gender_tag == "1girl")), None)
                    if local_fallback is not None:
                        local_objs = [local_fallback]
                if local_objs:
                    present_char_objs = local_objs
                    present_chars = [c.id for c in local_objs]
                    present_names = [c.name for c in local_objs]

            # Sync character state variants with active world (`game_avatar` vs `real_world`)
            for c_obj in present_char_objs:
                sv = c_obj.state_variants or {}
                if world in _AVATAR_WORLDS and "game_avatar" in sv:
                    panel_states[c_obj.id] = "game_avatar"
                elif world in ("dorm", "campus", "home", "office") and "real_world" in sv:
                    panel_states[c_obj.id] = "real_world"
            angle = _scene_camera(world, seg, _ANGLES[5 if role == PanelRole.IMPACT else min(p_idx, 4)])
            prev_pose = _gesture(seg, role.value, pose_index, prev_pose)
            pose_index += 1
            if is_cover:
                angle = "centered three-quarter view with clear open headroom"
            nat, dan = _translate_scene_to_visual_prompt(
                seg,
                role.value,
                present_names,
                is_mono and not (is_cover and cover_full_color),
                continuity_hint=cont_hint,
                char_objs=present_char_objs,
                scene_env_lock=env_lock_str,
                world=world,
                flashback=flashback,
                camera=angle, pose=prev_pose, outfit=world_state.outfits.get(world, ""),
            )
            if (is_lyrical_opener or is_lyrical_finale) and _is_interior(world, seg):
                label = "WORDLESS DISTANT ESTABLISHING OPENER" if is_lyrical_opener else "FULL-PAGE EMOTIONAL FINALE SPLASH"
                nat = f"{label}: quiet interior with visible enclosing walls and soft window light. {nat}"
            elif is_lyrical_opener:
                nat = (
                    "WORDLESS DISTANT ESTABLISHING OPENER (Lyrical Ma): ultra-wide pulled-back atmospheric panorama "
                    "showing the vast setting and sky with characters as small peaceful silhouettes in the landscape; "
                    f"generous visual breathing room, ZERO text clutter. {nat}"
                )
            elif is_lyrical_finale:
                nat = (
                    "FULL-PAGE EMOTIONAL FINALE SPLASH: museum-grade sweeping scenic panorama with generous open "
                    "composition and clean serene lower margin for a single poetic closing line. "
                    f"{nat}"
                )
            elif is_lyrical_ma_breath:
                nat = (
                    "SILENT EMOTIONAL MA BREATHER PANEL: quiet poetic environmental detail or contemplative "
                    f"pause without dialogue clutter. {nat}"
                )

            texts: list[TextOverlay] = []
            if is_cover:
                texts.append(
                    TextOverlay(
                        kind=BubbleKind.TITLE,
                        text=sanitize_bubble_text(title, kind="title"),
                        pos=(0.5, 0.085),
                        orientation="horizontal",
                        reading_order=1,
                    )
                )
            elif is_lyrical_opener or is_lyrical_ma_breath:
                # Strictly wordless breathing / establishing Ma panel (`0` speech bubbles!)
                texts = []
            elif is_lyrical_finale:
                # Full-page finale splash: 0 speech bubbles, at most 1 understated bottom narration caption!
                closing_line = sanitize_bubble_text(_lettering_excerpt(_clean_sentence_fragment(seg), 38), kind="narration")
                if closing_line:
                    texts.append(
                        TextOverlay(
                            kind=BubbleKind.NARRATION,
                            text=closing_line,
                            pos=(0.50, 0.89),
                            reading_order=1,
                        )
                    )
            else:
                dialogue_records = _extract_dialogue_records(seg, dialogue_speaker_names)
                if dialogue_records:
                    for d_i, (dlg, attributed_speaker) in enumerate(dialogue_records[:2], start=1):
                        excerpt = _lettering_excerpt(dlg, 36)
                        is_shout = _is_shout(excerpt)
                        b_kind = BubbleKind.SHOUT if is_shout else BubbleKind.SPEECH
                        pos_xy = smart_face_avoiding_pos(d_i - 1, len(dialogue_records[:2]), style.reading_direction.value)
                        speaker_name = attributed_speaker or (present_names[(d_i - 1) % len(present_names)] if present_names else "")
                        texts.append(
                            TextOverlay(
                                kind=b_kind,
                                speaker=speaker_name,
                                text=sanitize_bubble_text(excerpt, kind=b_kind.value),
                                pos=pos_xy,
                                tail_target=infer_tail_target(
                                    speaker_name,
                                    present_names,
                                    d_i - 1,
                                    len(dialogue_records[:2]),
                                    style.reading_direction.value,
                                ),
                                reading_order=d_i,
                            )
                        )
                elif p_idx == 0 or len(seg) > 15:
                    narr = sanitize_bubble_text(_lettering_excerpt(_clean_sentence_fragment(seg), 32), kind="narration")
                    if narr:
                        # Place narration in bottom outer corner on medium/closeup panels so wide
                        # horizontal captions NEVER cut across upper-center character foreheads/eyes!
                        is_horiz = str(getattr(style.text_orientation, "value", style.text_orientation) or "vertical").lower() == "horizontal"
                        if is_horiz and role in (PanelRole.MEDIUM, PanelRole.CLOSEUP, PanelRole.FULL):
                            pos_xy = (0.50, 0.87)
                        else:
                            pos_xy = smart_face_avoiding_pos(0, 1, style.reading_direction.value)
                        texts.append(
                            TextOverlay(
                                kind=BubbleKind.NARRATION,
                                text=narr,
                                pos=pos_xy,
                                reading_order=1,
                            )
                        )

            same_scene_cont = bool(
                prev_panel_loc_id
                and pnl_loc_id == prev_panel_loc_id
                and bool(set(present_chars) & prev_panel_cast)
            )
            prev_panel_loc_id = pnl_loc_id
            prev_panel_cast = set(present_chars)

            panels.append(
                PanelSpec(
                    id=f"p{pg_num}_{p_idx + 1}",
                    page=pg_num,
                    index_in_page=p_idx + 1,
                    role=role,
                    polygon=slot.polygon,
                    rect=slot.rect,
                    bleed=bool(slot.bleed),
                    gen_size=(gen_w, gen_h),
                    aspect_ratio=ar,
                    beat_summary=seg[:140],
                    location_id=pnl_loc_id,
                    character_ids=present_chars if role != PanelRole.SCENERY else [],
                    character_states=panel_states,
                    include_prev_panel_ref=same_scene_cont and world == prev_world and not flashback,
                    camera_angle=angle,
                    action_and_expression=nat,
                    prompt_natural=nat,
                    prompt_danbooru=dan,
                    texts=texts,
                    seed=10000 + pg_num * 100 + p_idx + 1,
                )
            )

            prev_world = world

        scene_change = bool(
            is_cover
            or local_page == 1
            or page_loc_id != prev_page_loc_id
            or page_world_before != prev_page_world
            or len(set(page_worlds)) > 1
        )
        prev_page_loc_id = page_loc_id
        prev_page_world = page_worlds[-1] if page_worlds else page_world_before
        pages.append(
            PageSpec(
                page=pg_num,
                template_id=tpl_id,
                summary=_clean_sentence_fragment(clean_web_novel_text(page_chunk)[:120]),
                location_id=page_loc_id,
                scene_change=scene_change,
                page_turn_hook=_build_page_turn_hook(page_chunk, pg_num, is_last_story_pg, used_hooks=used_hooks),
                panels=panels,
                color_mode_override=ColorMode.FULL_COLOR if (is_cover and cover_full_color) else None,
            )
        )

    manifest = existing or ProjectManifest(
        project_id=project_id, title=title, mode="novel2manga", language=language,
        style=style, source_story=clean_story[:20000],
    )
    manifest.characters, manifest.locations = characters, locations
    manifest.pages = prior + pages
    manifest.metadata.update(planner="studio_offline_fallback", pacing_mode=eff_pacing)
    if not append:
        manifest.metadata.pop("studio_visual_tags", None)
        manifest.metadata["cursor_char_offset"] = int(consumed_chars)
    compile_studio_panels(manifest, pages, planned=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return manifest


def build_offline_comic_manifest(
    *,
    project_id: str,
    title: str,
    source_inputs: list[Path],
    input_page_numbers: list[int] | None = None,
    style_preset: str,
    style_overrides: dict[str, Any] | None = None,
    redraw_mode: str = "auto",
    redraw_layout_mode: str = "preserve",
    max_pages: int = 4,
    panels_per_page: int = 4,
    page_start: int | None = None,
    page_end: int | None = None,
    page_range: str | None = None,
    fidelity: float | None = None,
    language: str = "zh",
    work_dir: Path,
) -> Any:
    """Create a ready-to-render `manga2manga` ProjectManifest from uploaded comic/images without LLM.

    Supports chapter/page-range slicing (`page_start`..`page_end` or `page_range`), the 4 commercial
    Comic-Redraw modes (`webcomic_to_anime_color`, `bw_to_full_color`, `bw_remaster_hd`, `style_transfer_2d`),
    fidelity slider (`0.0..1.0`), and deterministic `source_pages/source_page_XX.png` archiving for Side-by-Side Compare!
    """
    from mangaflow.core.comic_loader import extract_comic_pages
    from mangaflow.core.models import (
        PageSpec,
        PanelRole,
        PanelSpec,
        ProjectManifest,
        RedrawMode,
        SourceDomain,
    )
    from mangaflow.core.styles import build_style_spec
    from mangaflow.director.manga_redraw import _choose_best_template_for_units, detect_panels_from_page
    from mangaflow.director.templates import materialize_template
    from mangaflow.providers.base import pick_aspect_ratio, pick_sdxl_bucket

    from .panel_ops import clean_redraw_source, pick_moss_panel_size
    from .pro_presets import get_comic_redraw_mode

    curated_mode = get_comic_redraw_mode(redraw_mode)
    is_webcomic_anime = bool(curated_mode and curated_mode["id"] == "webcomic_to_anime_color")
    extra_redraw_neg = (
        "scanlation watermark, translator credit box, corner stamp, rough stick-figure sketch, "
        "garbled katakana, legacy speech bubble, Japanese text, Traditional Chinese text, speech bubble"
        if is_webcomic_anime
        else "watermark, legacy speech bubble, garbled text, speech bubble"
    )
    eff_style_overrides = dict(style_overrides or {})
    eff_style_preset = style_preset
    if curated_mode is not None:
        if curated_mode.get("color_mode") and curated_mode["id"] != "style_transfer_2d":
            eff_style_overrides["color_mode"] = curated_mode["color_mode"]
        if not eff_style_preset or eff_style_preset == "monochrome_seinen":
            eff_style_preset = str(curated_mode.get("recommended_style") or eff_style_preset or "watercolor_shojo")

    style = build_style_spec(eff_style_preset, eff_style_overrides)
    src_pages_dir = work_dir / "source_pages"
    src_crops_dir = work_dir / "source_crops"
    src_pages_dir.mkdir(parents=True, exist_ok=True)
    src_crops_dir.mkdir(parents=True, exist_ok=True)

    layout_mode = str(redraw_layout_mode or "preserve").lower()
    if layout_mode not in ("preserve", "repanel", "recompose"):
        layout_mode = "preserve"
    group_size = max(1, min(5, int(panels_per_page or 4)))
    # Resolve explicit chapter/page slice (`page_range` or `page_start..page_end`)
    eff_range = str(page_range or "").strip() or None
    eff_max_pages = max(1, int(max_pages or 4))
    if not eff_range and (page_start is not None or page_end is not None):
        p_lo = max(1, int(page_start or 1))
        p_hi = max(p_lo, int(page_end or (p_lo + eff_max_pages - 1)))
        eff_range = f"{p_lo}-{p_hi}"
        eff_max_pages = max(1, p_hi - p_lo + 1)

    # Replanning may read from our previous archive. Stage extraction before writing any
    # canonical page so a subset or reordered selection cannot overwrite an unread input.
    is_comic_archive = any(
        Path(p).is_file() and Path(p).suffix.lower() in {".pdf", ".cbz", ".cbr", ".zip", ".epub", ".mobi", ".azw", ".azw3"}
        for p in source_inputs
    )
    if layout_mode != "preserve" and page_end is None and not is_comic_archive:
        eff_max_pages *= group_size
        if page_start and not page_range:
            eff_range = f"{p_lo}-{p_lo + eff_max_pages - 1}"
    normalized_source_pages: list[Path] = []
    source_numbers: list[int] = []
    with TemporaryDirectory(dir=work_dir) as staging:
        extracted = extract_comic_pages(
            source_inputs, Path(staging), page_range=eff_range, max_pages=eff_max_pages,
            source_page_numbers=source_numbers,
            reading_direction=style.reading_direction,
        )
        if not extracted:
            raise ValueError("Unable to extract any pages from uploaded comic source.")
        if input_page_numbers and len(input_page_numbers) == len(source_inputs) and not is_comic_archive:
            # Replanning the project's own normalized archive retains original book numbering.
            source_numbers = [input_page_numbers[index - 1] for index in source_numbers]
        for pg_i, raw_sp in enumerate(extracted, start=1):
            canon_sp = src_pages_dir / f"source_page_{pg_i:02d}.png"
            with Image.open(raw_sp) as src_im:
                src_im.convert("RGB").save(canon_sp, format="PNG")
            normalized_source_pages.append(canon_sp)

    legacy_mode_str = str(curated_mode["legacy_redraw_mode"]) if curated_mode is not None else str(redraw_mode or "auto")
    try:
        rmode = RedrawMode(legacy_mode_str)
    except Exception:
        rmode = RedrawMode.AUTO

    # Compute fidelity-aware denoise (`fidelity=1.0` -> faithful 0.48, `fidelity=0.0` -> bold creative 0.78)
    eff_fidelity: float | None = None
    if fidelity is not None:
        eff_fidelity = max(0.0, min(1.0, float(fidelity)))
    elif curated_mode is not None:
        eff_fidelity = float(curated_mode.get("fidelity_default", 0.65))

    base_denoise = (
        round(0.78 - 0.30 * eff_fidelity, 2)
        if eff_fidelity is not None
        else (0.74 if layout_mode == "recompose" else (0.58 if rmode == RedrawMode.THREE_D_TO_2D else 0.65))
    )

    pages: list[PageSpec] = []
    cw, ch = style.page_width, style.page_height
    margin = style.margin

    # A unit is always a real detector box. Neither slicing a still into bands nor
    # cycling a short source list is permitted, including the final partial page.
    groups: list[list[dict[str, Any]]] = []
    sequence: list[dict[str, Any]] = []
    bindings: dict[str, dict[str, Any]] = {}
    for src_no, spath in enumerate(normalized_source_pages, 1):
        (iw, ih), boxes = detect_panels_from_page(spath, reading_direction=style.reading_direction)
        if not boxes:
            raise ValueError(f"No source panels detected in {spath.name}")
        units = []
        with Image.open(spath) as im:
            for idx, (x, y, w, h) in enumerate(boxes, 1):
                if min(x, y) < 0 or min(w, h) < 1 or x + w > iw or y + h > ih:
                    raise ValueError(f"Invalid source box on {spath.name}: {(x, y, w, h)}")
                raw = src_crops_dir / f"p{src_no}_src{idx}.png"
                clean = raw.with_stem(raw.stem + "_clean")
                crop = im.crop((x, y, x + w, y + h))
                crop.save(raw, format="PNG")
                clean.write_bytes(clean_redraw_source(raw))
                # Relate the prompt to measured source framing and distribution of light.
                luminance = ImageStat.Stat(crop.convert("L")).mean[0]
                tone = ("deep shadow masses" if luminance < 90 else
                        "high key negative space" if luminance > 180 else "balanced midtones")
                framing = ("wide horizontal staging" if w > 1.3 * h else
                           "vertical silhouette composition" if h > 1.2 * w else "compact central framing")
                units.append({
                    "source_page": src_no, "source_page_path": str(spath),
                    "source_page_number": source_numbers[src_no - 1],
                    "source_panel_path": str(clean), "raw_panel_path": str(raw),
                    "source_rect": [x, y, w, h], "source_size": [iw, ih],
                    "src_w": w, "src_h": h, "framing": f"{framing}, {tone}",
                })
        if layout_mode == "preserve" or is_comic_archive:
            if len(units) <= 5:
                groups.append(units)
            else:
                groups.extend(units[i:i + group_size] for i in range(0, len(units), group_size))
        else:
            sequence.extend(units)
    groups.extend(sequence[i:i + group_size] for i in range(0, len(sequence), group_size))

    mode_desc = (curated_mode or {}).get("prompt_directive") or {
        RedrawMode.COLORIZE: "Apply luminous cel color over the exact original ink contours",
        RedrawMode.REMASTER: "Refine the original ink contours, anatomy and crisp tonal edges",
        RedrawMode.MONOCHROME_INK: "Translate shading to black ink hatching and halftone screens",
        RedrawMode.THREE_D_TO_2D: "Translate rendered surfaces into hand drawn contours and cel shading",
        RedrawMode.TWO_D_TO_3D: "Rebuild the same silhouettes with volumetric lighting and depth",
    }.get(rmode, "Refine the original composition with clean controlled line weight and coherent lighting")
    from mangaflow.director.templates import PAGE_TEMPLATES

    _recompose_preferred = (
        "dynamic_4_slanted_bleed",
        "cinematic_4_strips",
        "escalation_5_dramatic",
        "dynamic_3_diagonal_cut",
        "dynamic_5_action",
        "shonen_4_l_focus",
    )
    _repanel_clean_preferred = (
        "balanced_4_portrait_grid",
        "balanced_4_portrait_stagger",
        "classic_4_grid",
        "balanced_3_portrait_flow",
        "classic_3_tiers",
        "classic_5_story",
    )
    recent: list[str] = []
    for pg_idx, group in enumerate(groups, 1):
        panels: list[PanelSpec] = []
        template_id, slots = "preserve", []
        if layout_mode != "preserve":
            if layout_mode == "recompose" and len(group) >= 3:
                recomp_cands = [
                    tid for tid in _recompose_preferred
                    if tid in PAGE_TEMPLATES and PAGE_TEMPLATES[tid].panel_count == len(group) and tid not in recent
                ]
                template_id = recomp_cands[0] if recomp_cands else _choose_best_template_for_units(
                    group, style, last_template_id=recent[-1] if recent else None, recent_templates=recent,
                )
            elif layout_mode == "repanel" and len(group) >= 3:
                template_id = _choose_best_template_for_units(
                    group, style, last_template_id=recent[-1] if recent else None, recent_templates=recent,
                )
                if template_id in _recompose_preferred:
                    clean_cands = [
                        tid for tid in _repanel_clean_preferred
                        if tid in PAGE_TEMPLATES and PAGE_TEMPLATES[tid].panel_count == len(group) and tid not in recent
                    ]
                    if clean_cands:
                        template_id = clean_cands[0]
            else:
                template_id = _choose_best_template_for_units(
                    group, style, last_template_id=recent[-1] if recent else None, recent_templates=recent,
                )
            recent.append(template_id)
            slots = materialize_template(template_id, style)
            if len(slots) != len(group):
                raise ValueError("Template does not match the number of source panels")
        for p_idx, unit in enumerate(group, 1):
            if slots:
                slot = slots[p_idx - 1]
                rect, poly, bleed, role = slot.rect, slot.polygon, slot.bleed, slot.suggested_role
            else:
                x, y, w, h = unit["source_rect"]
                iw, ih = unit["source_size"]
                # Round edges once, in half-open pixel coordinates. Never round width separately.
                left, right = (margin + round(v * (cw - 2 * margin) / iw) for v in (x, x + w))
                top, bottom = (margin + round(v * (ch - 2 * margin) / ih) for v in (y, y + h))
                rect = (left, top, max(1, right - left), max(1, bottom - top))
                poly = [(left, top), (right, top), (right, bottom), (left, bottom)]
                bleed, role = False, PanelRole.MEDIUM
            rw, rh = rect[2:]
            pid = f"p{pg_idx}_{p_idx}"
            bindings[pid] = unit
            action = (
                f"{mode_desc}. Match the supplied image exactly: {unit['framing']}. "
                "Keep the original subject count, facial features, gaze, clothing, pose, action direction, "
                "camera perspective, background landmarks and depth order. Restore the underlying scenery "
                "behind erased marks. Keep every subject inside the frame."
            )
            panels.append(PanelSpec(
                id=pid, page=pg_idx, index_in_page=p_idx, role=role,
                polygon=poly, rect=rect, bleed=bleed,
                gen_size=(pick_moss_panel_size if is_webcomic_anime else pick_sdxl_bucket)(rw, rh),
                aspect_ratio=pick_aspect_ratio(rw, rh), beat_summary=unit["framing"],
                action_and_expression=action, prompt_natural=action,
                prompt_danbooru=f"{unit['framing']}, source pose, original perspective, detailed lineart",
                negative_prompt=extra_redraw_neg, redraw_source_path=unit["source_panel_path"],
                redraw_mode=rmode, redraw_denoise=base_denoise, redraw_layout_mode=layout_mode,
                pose_fidelity="strict", source_erase_hints="old lettering, balloons, logos, watermarks",
                source_domain=SourceDomain.THREE_D if rmode == RedrawMode.THREE_D_TO_2D else SourceDomain.MANGA,
                seed=20000 + pg_idx * 100 + p_idx,
            ))
        compare_path = group[0]["source_page_path"]
        if slots and len(group) > 1:
            # Side-by-side comparison follows the output's reading order, including cross-page groups.
            sheet = Image.new("RGB", (cw, ch), "white")
            for slot, unit in zip(slots, group, strict=True):
                x, y, w, h = slot.rect
                with Image.open(unit["raw_panel_path"]) as src:
                    thumb = ImageOps.contain(src, (w, h))
                    sheet.paste(thumb, (x + (w - thumb.width) // 2, y + (h - thumb.height) // 2))
            compare_path = str(src_pages_dir / f"compare_{pg_idx:02d}.png")
            sheet.save(compare_path)
        pages.append(PageSpec(
            page=pg_idx, template_id=template_id, panels=panels,
            summary=f"{layout_mode} · {len(group)} source frames", source_manga_page_path=compare_path,
            source_page_number=group[0]["source_page_number"],
            source_page_numbers=list(dict.fromkeys(unit["source_page_number"] for unit in group)),
        ))

    manifest = ProjectManifest(
        project_id=project_id,
        title=title,
        mode="manga2manga",
        language=language,
        style=style,
        source_pages=[str(p) for p in normalized_source_pages],
        pages=pages,
        metadata={
            "planner": "studio_offline_fallback",
            "redraw_mode": str(curated_mode["id"]) if curated_mode is not None else rmode.value,
            "legacy_redraw_mode": rmode.value,
            "redraw_layout_mode": layout_mode,
            "page_range": eff_range or "",
            "fidelity": eff_fidelity,
            "source_panels": bindings,
            "source_page_numbers": source_numbers,
            "panels_per_page": group_size,
        },
    )
    compile_studio_panels(manifest, manifest.pages, planned=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return manifest


def append_offline_novel_pages(
    manifest: Any,
    *,
    pages_to_add: int,
    story_excerpt: str,
    work_dir: Path,
) -> list[Any]:
    """Append `pages_to_add` new pages onto an existing `ProjectManifest`, strictly inheriting its bible & style."""
    previous_count = len(manifest.pages)
    build_offline_novel_manifest(
        project_id=manifest.project_id, title=manifest.title, story_text=story_excerpt,
        style_preset=manifest.style.preset, existing=manifest, append=True,
        pages_count=pages_to_add, pacing_mode=manifest.metadata.get("pacing_mode", "balanced"),
        work_dir=work_dir,
    )
    return manifest.pages[previous_count:]


_PSYCH_CUES_RE = re.compile(
    r"想起|回忆|心想|心里|内心|思绪|沉默|叹了口气|愣了|恍惚|失魂落魄|泪水|眼泪|怀念|害怕|懊悔|明白|懂得|遗言|遗书|梦中|噩梦|往事|"
    r"remember|thought|memory|silent|tears|heart|regret|dream|farewell|letter",
    re.I,
)

_MAJOR_TIMESKIP_RE = re.compile(
    r"(?:五十年后|几十年后|半个世纪|十几年后|多年后|数十年后|数年前|十五岁|十四岁|十二岁|间奏|次年|"
    r"fifty\s+years?\s+later|50\s+years?\s+later|decades?\s+later|years?\s+later|interlude)",
    re.I,
)


def estimate_adaptation_pacing(
    story_text: str,
    *,
    target_chars_per_page: int = 380,
) -> dict[str, Any]:
    """Compute a commercial manga page budget & narrative density profile from raw novel prose.

    Commercial full-color / anime manga typically adapts 300-450 CJK chars per page (4-5 panels/page),
    plus dedicated breathing space for heavy psychological reflection and major time-skip bridges.
    """
    clean = str(story_text or "").strip()
    total_chars = len(re.sub(r"\s+", "", clean))
    paragraphs = [p.strip() for p in re.split(r"\n+", clean) if p.strip()]
    psych_hits = len(_PSYCH_CUES_RE.findall(clean))
    timeskip_hits = len(_MAJOR_TIMESKIP_RE.findall(clean))
    dialog_count = len(re.findall(r"[「“『\"][^」”』\"\n]{2,80}[」”』\"]", clean))

    eff_cpp = max(240, min(500, int(target_chars_per_page or 380)))
    base_pages = max(2, int(math.ceil(total_chars / float(eff_cpp))))
    # Heavy psychological prose needs silent Ma ("间") breath room; major time skips need bridge pages!
    psych_bonus = min(3, psych_hits // 14)
    bridge_bonus = min(3, max(0, timeskip_hits // 3))
    rec_pages = max(3, min(32, base_pages + psych_bonus + bridge_bonus))
    min_pages = max(2, int(round(rec_pages * 0.80)))
    max_pages = min(40, int(round(rec_pages * 1.25)))

    return {
        "total_chars": total_chars,
        "paragraph_count": len(paragraphs),
        "dialogue_count": dialog_count,
        "psychological_cue_count": psych_hits,
        "timeskip_cue_count": timeskip_hits,
        "recommended_pages": rec_pages,
        "recommended_range": [min_pages, max_pages],
        "target_chars_per_page": eff_cpp,
        "estimated_chars_per_page": round(total_chars / max(1, rec_pages), 1),
    }


def build_adaptation_outline(
    story_text: str,
    *,
    title: str = "",
    target_pages: int | None = None,
    target_chars_per_page: int = 380,
) -> dict[str, Any]:
    """Generate a structured multi-act Beat Sheet & Pacing Outline (Step 2.5) BEFORE panel generation.

    Allocates page ranges, rhythm templates (`psych_5_montage`, `wide_crowd_4_asymmetric`,
    `bridge_3_passage`, `finale_2_spread_impact`), page moods (`present`/`flashback`/`time_bridge`),
    psychological silent-breath budgets, and exact character cursor offsets per act.
    """
    clean = str(story_text or "").strip()
    pacing = estimate_adaptation_pacing(clean, target_chars_per_page=target_chars_per_page)
    total_pages = max(3, min(36, int(target_pages or pacing["recommended_pages"])))
    paragraphs = [p.strip() for p in re.split(r"\n+", clean) if p.strip()] or [clean]

    # Partition paragraphs into ~4-6 narrative acts proportional to character weight
    n_acts = max(3, min(6, int(round(total_pages / 3.2))))
    total_len = sum(len(p) for p in paragraphs) or 1
    target_act_chars = total_len / float(n_acts)

    raw_acts: list[tuple[int, int, str]] = []
    cur_start = 0
    cur_buf: list[str] = []
    cur_chars = 0
    cursor = 0
    for p_idx, para in enumerate(paragraphs):
        cur_buf.append(para)
        cur_chars += len(para)
        cursor += len(para) + 1
        remaining_acts = n_acts - len(raw_acts) - 1
        remaining_paras = len(paragraphs) - p_idx - 1
        if remaining_acts > 0 and (cur_chars >= target_act_chars or remaining_paras <= remaining_acts):
            act_text = "\n\n".join(cur_buf)
            raw_acts.append((cur_start, cursor, act_text))
            cur_start = cursor
            cur_buf = []
            cur_chars = 0
    if cur_buf:
        raw_acts.append((cur_start, cursor, "\n\n".join(cur_buf)))

    # Distribute `total_pages` across acts proportional to char length (minimum 1 page per act)
    weights = [max(1, len(a[2])) for a in raw_acts]
    w_sum = sum(weights) or 1
    act_pages = [max(1, int(round(total_pages * (w / w_sum)))) for w in weights]
    while sum(act_pages) > total_pages:
        idx_max = max(range(len(act_pages)), key=lambda i: act_pages[i])
        if act_pages[idx_max] > 1:
            act_pages[idx_max] -= 1
        else:
            break
    while sum(act_pages) < total_pages:
        idx_max = max(range(len(weights)), key=lambda i: weights[i] / max(1, act_pages[i]))
        act_pages[idx_max] += 1

    acts_out: list[dict[str, Any]] = []
    pg_cursor = 1
    for a_idx, ((s_off, e_off, atext), npg) in enumerate(zip(raw_acts, act_pages), start=1):
        has_ts = bool(re.search(r"五十年后|几十年后|半个世纪|十几年后|多年后|50\s*years?\s*later|decades?\s+later", atext, re.I))
        has_fb = bool(re.search(r"十二岁|十四岁|十五岁|回忆|小时候|那年|天台|往事|flashback", atext, re.I))
        psych_n = len(_PSYCH_CUES_RE.findall(atext))
        is_finale = a_idx == len(raw_acts)

        if has_ts and is_finale:
            pacing_mode = "time_bridge_and_finale"
            rec_tpls = ["psych_5_montage", "bridge_3_passage", "finale_2_spread_impact"]
            page_mood = "time_bridge"
        elif has_fb and psych_n >= 4:
            pacing_mode = "psychological_flashback"
            rec_tpls = ["psych_5_montage", "wide_crowd_4_asymmetric"]
            page_mood = "flashback"
        elif psych_n >= 4:
            pacing_mode = "psychological"
            rec_tpls = ["psych_5_montage", "wide_crowd_4_asymmetric"]
            page_mood = "present"
        else:
            pacing_mode = "narrative_dialogue"
            rec_tpls = ["wide_crowd_4_asymmetric", "dialogue_6_beat"]
            page_mood = "present"

        acts_out.append({
            "act": a_idx,
            "title": f"第 {a_idx} 幕" + (f"（{title}）" if a_idx == 1 and title else ""),
            "page_start": pg_cursor,
            "page_end": pg_cursor + npg - 1,
            "page_count": npg,
            "pacing_mode": pacing_mode,
            "recommended_templates": rec_tpls,
            "default_page_mood": page_mood,
            "requires_transition_bridge": has_ts,
            "silent_breath_panels_target": max(1, npg // 2),
            "start_char": s_off,
            "end_char": e_off,
            "char_count": len(re.sub(r"\s+", "", atext)),
            "excerpt_preview": re.sub(r"\s+", " ", atext)[:110],
        })
        pg_cursor += npg

    return {
        "title": title,
        "total_pages": total_pages,
        "pacing_metrics": pacing,
        "acts": acts_out,
    }
