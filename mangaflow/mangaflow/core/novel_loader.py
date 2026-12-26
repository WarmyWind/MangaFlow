"""Universal Long-Form Novel Loader, Ad Cleaner & Intelligent Chapter Splitter.

Handles real-world TXT / Markdown novels across encodings (`utf-8-sig`, `utf-8`, `gb18030`,
`gbk`, `utf-16`), strips common e-book download-site ad headers/footers, and splits chapters
robustly across 4 universal strategies without misclassifying prose dialogue sentences:
1. Standard Chinese chapter headings (`第一章 ...`, `楔子`, `序章`, `尾声`, `番外`) with strict prose exclusion
2. Book-title prefix headings (`<BookTitle> <ChapterTitle>`, auto-detected from filename stem or high-frequency prefix)
3. English chapter headings (`Chapter 1 ...`, `Prologue`, `Epilogue`)
4. Paragraph-boundary auto-chunking fallback for unchaptered prose
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ChapterInfo:
    """Single detected chapter with 1-based index, title, and cleaned body text."""

    index: int
    title: str
    text: str

    @property
    def char_count(self) -> int:
        return len(self.text)

    def to_dict(self) -> dict[str, object]:
        return {
            "index": self.index,
            "title": self.title,
            "chars": self.char_count,
        }


# Common e-book site ad / boilerplate line patterns (stripped generically on load)
_AD_LINE_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"您下载的该电子书来自", re.I),
    re.compile(r"欢迎访问\s*[:：]?\s*(?:https?://|www\.)", re.I),
    re.compile(r"更多\s*txt\s*小说", re.I),
    re.compile(r"欢迎加入论坛讨论", re.I),
    re.compile(r"该章节的地址\s*[:：]", re.I),
    re.compile(r"(?:txtsk\.com|b\.faloo\.com|4020\.cn)", re.I),
    re.compile(r"飞卢小说网.*欢迎广大书友", re.I),
    re.compile(r"最新、最快、最火的连载作品", re.I),
    re.compile(r"请记住本站域名|手机阅读请访问|本书由.*整理|版权归原作者所有", re.I),
    re.compile(r"^\s*(?:https?://\S+|www\.\S+)\s*$", re.I),
    re.compile(r"^\s*[-_=*~—－＝＿]{6,}\s*$"),
]

# Prose disqualifier patterns — reject full sentences & dialogue lines while allowing short titles with quotes/?/!
_PROSE_SENTENCE_RE = re.compile(r"[。；;]|[:：][“\"「『]")

# Strategy 1: Standard Chinese chapters & prologues (guarding against prose nouns like 卷轴/回合/部门/部分/节目)
_ZH_STD_CHAPTER_RE = re.compile(
    r"^(?:"
    r"第\s*[零一二三四五六七八九十百千万两0-9]+\s*(?:章|篇|集|节(?!目|奏|气|日|省|约|拍|点)|卷(?!轴|尺|烟|发|曲)|回(?!合|忆|头|家|来|去|答|应|复)|部(?!门|落|分|位|队|长))"
    r"|(?:楔子|序章|序幕|引子|尾声|终章|番外(?:[零一二三四五六七八九十0-9\s:：\-—].*)?)"
    r")(?:\s*[:：\-—]?\s*.*)?$"
)

# Strategy 3: English chapters
_EN_CHAPTER_RE = re.compile(
    r"^(?:chapter\s+(?:\d+|[ivxlcdm]+)|prologue|epilogue|part\s+(?:\d+|[ivxlcdm]+))(?:\s*[:\-—].*)?$",
    re.I,
)


def decode_novel_bytes(raw: bytes) -> tuple[str, str]:
    """Decode raw novel bytes across UTF-8-BOM, UTF-8, UTF-16, GB18030, and GBK without crashing."""
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16"), "utf-16"
    for enc in ("utf-8-sig", "utf-8", "gb18030", "gbk", "utf-16"):
        try:
            return raw.decode(enc), enc
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace"), "utf-8-replace"


def clean_novel_text(text: str) -> str:
    """Normalize line endings and strip common TXT download-site advertisement lines."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned_lines: list[str] = []
    for ln in text.split("\n"):
        stripped = ln.strip()
        if any(pat.search(stripped) for pat in _AD_LINE_PATTERNS):
            continue
        cleaned_lines.append(ln.rstrip())
    joined = "\n".join(cleaned_lines)
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()


def load_novel_text(path: str | Path) -> str:
    """Read, auto-decode, and clean a novel file (supports UTF-8/BOM, GB18030/GBK, UTF-16)."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Input novel file not found: {p}")
    raw = p.read_bytes()
    decoded, _enc = decode_novel_bytes(raw)
    return clean_novel_text(decoded)


def _is_valid_heading_line(line: str, max_len: int = 38, *, allow_sentence_punct: bool = False) -> bool:
    s = line.strip()
    if not s or len(s) > max_len:
        return False
    if not allow_sentence_punct and _PROSE_SENTENCE_RE.search(s):
        return False
    if s.endswith("。") and not s.endswith("】"):
        return False
    if ("，" in s or "," in s) and len(s) > 22:
        return False
    return True


def _slice_by_heading_indices(lines: list[str], hits: list[tuple[int, str]]) -> list[ChapterInfo]:
    """Convert matched `(line_index, display_title)` anchors into non-empty `ChapterInfo` entries."""
    chapters: list[ChapterInfo] = []
    for idx_pos, (start_line, title) in enumerate(hits):
        end_line = hits[idx_pos + 1][0] if idx_pos + 1 < len(hits) else len(lines)
        body_lines = lines[start_line + 1 : end_line]
        body = re.sub(r"\n{3,}", "\n\n", "\n".join(body_lines)).strip()
        # Skip empty volume/TOC stub headers (e.g., "第一卷" immediately followed by "第一章")
        if len(body) < 15:
            continue
        chapters.append(ChapterInfo(index=len(chapters) + 1, title=title.strip(), text=f"{title.strip()}\n\n{body}"))
    return chapters


def _detect_book_prefix_hits(lines: list[str], filename_stem: str = "") -> list[tuple[int, str]]:
    """Detect Strategy 2: `<BookTitle> <ChapterTitle>` repeated-prefix chapter lines."""
    # Candidate 2a: explicit filename stem prefix (e.g. "微微一笑很倾城 被抛弃了")
    stem = filename_stem.strip()
    if len(stem) >= 2:
        pat = re.compile(rf"^{re.escape(stem)}[\s\u3000:：\-—]+(.+)$")
        stem_hits: list[tuple[int, str]] = []
        for i, ln in enumerate(lines):
            s = ln.strip()
            if not _is_valid_heading_line(s, max_len=52, allow_sentence_punct=True):
                continue
            m = pat.match(s)
            if m:
                sub = m.group(1).strip()
                if sub and len(sub) <= 40:
                    stem_hits.append((i, sub))
        if len(stem_hits) >= 2:
            return stem_hits

    # Candidate 2b: high-frequency repeated prefix token even if file was renamed (e.g. `novel.txt`)
    prefix_counts: Counter[str] = Counter()
    for ln in lines:
        s = ln.strip()
        if not _is_valid_heading_line(s, max_len=48):
            continue
        parts = re.split(r"[\s\u3000]+", s, maxsplit=1)
        if len(parts) == 2 and 2 <= len(parts[0]) <= 24 and 1 <= len(parts[1]) <= 32:
            prefix_counts[parts[0]] += 1

    if prefix_counts:
        top_prefix, count = prefix_counts.most_common(1)[0]
        if count >= 3:
            pat = re.compile(rf"^{re.escape(top_prefix)}[\s\u3000]+(.+)$")
            auto_hits: list[tuple[int, str]] = []
            for i, ln in enumerate(lines):
                s = ln.strip()
                if not _is_valid_heading_line(s, max_len=48):
                    continue
                m = pat.match(s)
                if m:
                    auto_hits.append((i, m.group(1).strip()))
            if len(auto_hits) >= 3:
                return auto_hits
    return []


def split_chapters(
    text: str,
    filename_stem: str = "",
    *,
    fallback_chunk_chars: int = 8000,
) -> list[ChapterInfo]:
    """Split cleaned novel text into ordered chapters using 4 cascading universal strategies."""
    cleaned = clean_novel_text(text)
    if not cleaned:
        return []
    lines = cleaned.split("\n")

    # Strategy 1: Standard Chinese chapters (`第X章/节/卷/回/部`, `楔子`, `序章`), strictly excluding prose sentences
    zh_hits: list[tuple[int, str]] = []
    for i, ln in enumerate(lines):
        s = ln.strip()
        if not _is_valid_heading_line(s, max_len=40):
            continue
        if _ZH_STD_CHAPTER_RE.match(s):
            # Extra guard against short prose like "第三节比赛开始，..." containing a comma after `节`
            if ("，" in s or "," in s) and len(s) > 22:
                continue
            zh_hits.append((i, s))
    if len(zh_hits) >= 2:
        chaps = _slice_by_heading_indices(lines, zh_hits)
        if chaps:
            return chaps

    # Strategy 2: Book-title prefix chapters (`微微一笑很倾城 被抛弃了` / auto-detected repeated prefix)
    pref_hits = _detect_book_prefix_hits(lines, filename_stem=filename_stem)
    if pref_hits:
        chaps = _slice_by_heading_indices(lines, pref_hits)
        if chaps:
            return chaps

    # Strategy 3: English chapters (`Chapter 1`, `Prologue`, ...)
    en_hits: list[tuple[int, str]] = []
    for i, ln in enumerate(lines):
        s = ln.strip()
        if not _is_valid_heading_line(s, max_len=60):
            continue
        if _EN_CHAPTER_RE.match(s):
            en_hits.append((i, s))
    if len(en_hits) >= 2:
        chaps = _slice_by_heading_indices(lines, en_hits)
        if chaps:
            return chaps

    # Strategy 1 single-chapter edge case (e.g. short story with one "第一章" header)
    if len(zh_hits) == 1:
        chaps = _slice_by_heading_indices(lines, zh_hits)
        if chaps:
            return chaps
    if len(en_hits) == 1:
        chaps = _slice_by_heading_indices(lines, en_hits)
        if chaps:
            return chaps

    # Strategy 4: Fallback paragraph-boundary auto-chunking
    if len(cleaned) <= fallback_chunk_chars:
        title = filename_stem.strip() or "全文"
        return [ChapterInfo(index=1, title=title, text=cleaned)]

    paragraphs = [p.strip() for p in re.split(r"\n{2,}", cleaned) if p.strip()]
    chunks: list[ChapterInfo] = []
    buf: list[str] = []
    cur_len = 0
    for para in paragraphs:
        if buf and cur_len + len(para) + 2 > fallback_chunk_chars:
            part_no = len(chunks) + 1
            chunks.append(ChapterInfo(index=part_no, title=f"第 {part_no} 节（自动分块）", text="\n\n".join(buf)))
            buf = [para]
            cur_len = len(para)
        else:
            buf.append(para)
            cur_len += len(para) + 2
    if buf:
        part_no = len(chunks) + 1
        chunks.append(ChapterInfo(index=part_no, title=f"第 {part_no} 节（自动分块）", text="\n\n".join(buf)))
    return chunks


_ZH_NUM_MAP = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_ZH_UNIT_MAP = {"十": 10, "百": 100, "千": 1000, "万": 10000}
_CHAPTER_NUM_EXTRACT_RE = re.compile(r"^第\s*([零〇一二两三四五六七八九十百千万0-9]+)\s*[章节回集篇]")


def _parse_chapter_ordinal(title: str) -> int | None:
    """Parse Chinese or Arabic chapter number from a standard `第X章` heading (returns None if non-numbered)."""
    m = _CHAPTER_NUM_EXTRACT_RE.match(title.strip())
    if not m:
        return None
    raw = m.group(1)
    if raw.isdigit():
        return int(raw)
    total = 0
    section = 0
    num = 0
    for ch in raw:
        if ch in _ZH_NUM_MAP:
            num = _ZH_NUM_MAP[ch]
        elif ch in _ZH_UNIT_MAP:
            unit = _ZH_UNIT_MAP[ch]
            if unit == 10000:
                section = (section + num) * unit
                total += section
                section = 0
            else:
                if num == 0 and unit == 10:
                    num = 1
                section += num * unit
            num = 0
        else:
            return None
    val = total + section + num
    return val if val > 0 else None


def detect_chapter_number_anomalies(chapters: list[ChapterInfo]) -> dict[str, object]:
    """Detect skipped or out-of-order chapter ordinals in numbered source novels."""
    gaps: list[str] = []
    out_of_order: list[str] = []
    prev_ord: int | None = None
    for ch in chapters:
        cur_ord = _parse_chapter_ordinal(ch.title)
        if cur_ord is None:
            continue
        if prev_ord is not None:
            if cur_ord < prev_ord:
                out_of_order.append(f"#{ch.index}: {prev_ord}->{cur_ord}")
            elif cur_ord > prev_ord + 1:
                gaps.append(f"#{ch.index}: {prev_ord}->{cur_ord}")
        prev_ord = cur_ord
    return {
        "has_anomalies": bool(gaps or out_of_order),
        "gap_count": len(gaps),
        "out_of_order_count": len(out_of_order),
        "samples": (gaps + out_of_order)[:5],
    }


def _truncate_at_paragraph_boundary(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    # Prefer double-newline paragraph break, else single newline, else Chinese/English period
    for sep in ("\n\n", "\n", "。", "."):
        pos = cut.rfind(sep)
        if pos >= int(max_chars * 0.55):
            return cut[: pos + len(sep)].strip()
    return cut.strip()


def select_novel_excerpt(
    path: str | Path,
    *,
    chapter: int | None = None,
    chapter_range: str | None = None,
    max_chars: int = 16000,
) -> tuple[str, dict[str, object]]:
    """Load a novel, optionally extract a chapter or chapter range, and safely cap to `max_chars`.

    Returns `(selected_text, info_dict)` where `info_dict` contains chapter counts, selection label,
    and whether truncation occurred.
    """
    p = Path(path)
    full_text = load_novel_text(p)
    chapters = split_chapters(full_text, filename_stem=p.stem)

    if chapter is not None and chapter_range:
        raise ValueError("Cannot specify both --chapter and --chapter-range at the same time.")

    selected_label = "全文"
    truncated = False
    if chapter is not None:
        if not chapters:
            raise ValueError(f"No chapters found in '{p.name}'.")
        if chapter < 1 or chapter > len(chapters):
            raise ValueError(f"Chapter {chapter} out of range (detected {len(chapters)} chapters in '{p.name}').")
        ch = chapters[chapter - 1]
        selected = ch.text
        orig_len = len(selected)
        selected_label = f"第 {ch.index} 章: {ch.title}"
    elif chapter_range:
        m = re.match(r"^\s*(\d+)\s*[-~:]\s*(\d+)\s*$", chapter_range)
        if not m:
            raise ValueError(f"Invalid --chapter-range '{chapter_range}'. Expected format like '1-2'.")
        start_c, end_c = int(m.group(1)), int(m.group(2))
        if start_c < 1 or end_c < start_c or end_c > len(chapters):
            raise ValueError(
                f"Chapter range {start_c}-{end_c} out of range (detected {len(chapters)} chapters in '{p.name}')."
            )
        picked = chapters[start_c - 1 : end_c]
        selected = "\n\n".join(c.text for c in picked)
        orig_len = len(selected)
        selected_label = f"第 {start_c}–{end_c} 章 ({' / '.join(c.title for c in picked)})"
    else:
        selected = full_text
        orig_len = len(selected)
        if max_chars > 0 and len(selected) > max_chars and len(chapters) >= 2:
            # Auto-fit whole leading chapters cleanly up to max_chars before falling back to paragraph cut
            fitted: list[ChapterInfo] = []
            acc = 0
            for c in chapters:
                if fitted and acc + len(c.text) + 2 > max_chars:
                    break
                fitted.append(c)
                acc += len(c.text) + 2
            selected = "\n\n".join(c.text for c in fitted)
            truncated = True
            selected_label = f"前 {len(fitted)} 章（自动按 --max-chars={max_chars} 截断）"

    if max_chars > 0 and len(selected) > max_chars:
        selected = _truncate_at_paragraph_boundary(selected, max_chars)
        truncated = True

    info: dict[str, object] = {
        "total_chapters": len(chapters),
        "selection": selected_label,
        "original_chars": orig_len,
        "used_chars": len(selected),
        "truncated": truncated,
    }
    return selected, info


_ZH_DIGIT_MAP = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_ZH_UNIT_MAP = {"十": 10, "百": 100, "千": 1000, "万": 10000}
_CHAPTER_NUM_EXTRACT_RE = re.compile(
    r"(?:^第\s*([零〇一二两三四五六七八九十百千万0-9]+)\s*(?:章|回|节|篇|集)|^chapter\s+(\d+))",
    re.I,
)


def _parse_cn_or_arabic_num(token: str) -> int | None:
    s = token.strip()
    if not s:
        return None
    if s.isdigit():
        return int(s)
    total = 0
    section = 0
    cur = 0
    for ch in s:
        if ch in _ZH_DIGIT_MAP:
            cur = _ZH_DIGIT_MAP[ch]
        elif ch in _ZH_UNIT_MAP:
            unit = _ZH_UNIT_MAP[ch]
            if unit == 10000:
                section = (section + cur) * unit
                total += section
                section = 0
                cur = 0
            else:
                if cur == 0 and unit == 10 and section == 0:
                    cur = 1
                section += cur * unit
                cur = 0
        else:
            return None
    val = total + section + cur
    return val if val > 0 else None


def detect_chapter_numbering_anomaly(chapters: list[ChapterInfo]) -> bool:
    """Return True if parsed source chapter numbers jump or appear out of order."""
    nums: list[int] = []
    for ch in chapters:
        m = _CHAPTER_NUM_EXTRACT_RE.match(ch.title.strip())
        if not m:
            continue
        raw_num = m.group(1) or m.group(2) or ""
        parsed = _parse_cn_or_arabic_num(raw_num)
        if parsed is not None:
            nums.append(parsed)
    if len(nums) < 2:
        return False
    for prev, nxt in zip(nums, nums[1:]):
        if nxt <= prev or (nxt - prev) > 1:
            return True
    return False
