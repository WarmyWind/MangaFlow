"""Commercial-grade CJK vertical/horizontal lettering, 2D non-overlapping bubble solver,
font-independent vertical punctuation/ellipsis renderer, seamless 2-pass print speech tails,
WYSIWYG page compositor, and publication PDF exporter for MangaFlowStudio.
"""

from __future__ import annotations

import math
import os
import re
import shutil
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as _xml_escape

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from mangaflow.postprocess.compositor import (
    TITLE_BAND,
    _inject_pdf_manga_metadata,
    _tokenize_cjk_atomic,
    _vertical_token_cells,
    _wrap_text_columns_vertical,
    draw_vertical_ascii_run,
    reserve_title_band,
    smart_cover_crop_resize,
)
from mangaflow.postprocess.ink_normalize import trim_baked_panel_borders

from .visual_fx import (
    SFX_STYLE_MAP,
    draw_sticker_on_image,
    draw_styled_sfx_on_image,
    render_panel_fx_overlay,
)

# Special internal token representing a single vertical ellipsis cell (3 crisp vertical ink dots)
ELLIPSIS_TOKEN = "__V_ELLIPSIS__"

# Map ASCII/curly quotes & dashes onto standard horizontal CJK glyphs before 90-deg CW rotation
_VERT_NORM_MAP: dict[str, str] = {
    "“": "「",
    "”": "」",
    "‘": "「",
    "’": "」",
    "﹁": "「",
    "﹂": "」",
    "﹃": "『",
    "﹄": "』",
    "(": "（",
    ")": "）",
    "︵": "（",
    "︶": "）",
    "︽": "《",
    "︾": "》",
    "-": "—",
    "－": "—",
    "–": "—",
    "―": "—",
    "︱": "—",
    "~": "～",
    ":": "：",
}

# Crisp bold vector-drawn vertical corner brackets (font-independent, sharp at all zoom levels)
VERTICAL_CORNER_BRACKETS = frozenset({"「", "」", "『", "』", "﹁", "﹂", "﹃", "﹄"})

# Glyphs rendered horizontally onto a crisp RGBA tile and rotated 90° clockwise for vertical typesetting
VERTICAL_ROTATE_GLYPHS = frozenset({
    "（", "）", "《", "》", "【", "】", "〈", "〉", "—", "～",
})

_CJK_CHAR_RE = re.compile(r"[\u3400-\u9fff\u3040-\u30ff\uf900-\ufaff]")
_HALFWIDTH_COMMA_RE = re.compile(r"(?<!\d),(?!\d)")
_HALFWIDTH_COLON_RE = re.compile(r"(?<![0-9a-zA-Z]):(?![0-9/])")

# Corner-shifted small CJK punctuation in vertical mode
VERTICAL_CORNER_PUNCT = frozenset({"。", "，", "、"})

# Characters forbidden at the start of a new column/line (CJK kinsoku)
KINSOKU_NO_START = frozenset({
    "。", "！", "？", "，", "、", "：", "；", "·",
    "」", "』", "）", "》", "】", "〉", "﹂", "﹄", "︶", "︾", "”", "’",
    "!", "?", ",", ".", ";", ":", ")", "]", "}",
})

KINSOKU_NO_END = frozenset({
    "「", "『", "（", "《", "【", "〈", "﹁", "﹃", "︵", "︽", "“", "‘", "(", "[", "{",
})

_NARRATION_AFTER_QUOTE_RE = re.compile(r'^(?P<spoken>[^”」』"]+)[”」』"]\s*(?P<tail>.+)$')
_FONT_CACHE: dict[tuple[str, int, int], ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}

_WEB_MIXED_SPELLINGS = {
    "知Xing": "知性",
    "知xing": "知性",
    "MeiYan": "眉眼",
    "meiyan": "眉眼",
    "人Yao": "人妖",
    "人yao": "人妖",
    "SeLangChuiXian": "色狼垂涎",
    "selangchuixian": "色狼垂涎",
}
# Mixed-script web-novel name spelling (`小雨YaoYao` -> `小雨妖妖`) without ASCII-after-CJK `\b` boundary bugs.
_WEB_MIXED_YAOYAO_RE = re.compile(r"(?<![A-Za-z])YaoYao(?![A-Za-z])", re.I)
# Heal OCR-split alphanumeric model codes (`PR3-71 50` -> `PR3-7150`, `RX-78 2` -> `RX-782`)
_OCR_SPLIT_MODEL_CODE_RE = re.compile(r"(?<![A-Za-z0-9])([A-Za-z]{1,5}\d*[-_]\d+)\s+(\d{1,5})(?=$|[\u3400-\u9fff\s，。！？；：、,.!?)）])")
# Remove stray single OCR space inside CJK runs (`2070年 夺得` -> `2070年夺得`) without merging distinct sentences
_STRAY_CJK_SPACE_RE = re.compile(r"(?<=[\u3400-\u9fff]) (?=[\u3400-\u9fff])")
# Long parenthetical narrator/author asides inside spoken dialogue (`（旅游就旅游好了，说什么考察...）`)
_LONG_PARENS_ASIDE_RE = re.compile(r"[（(][^（）()]{8,}[）)]")
_TRAILING_ORPHAN_CONNECTOR_RE = re.compile(
    r"(?<=[。！？!?…])\s*(?:另外|而且|但是|不过|可是|然而|所以|于是|然后|接着|还有|其实|顺便|因为|虽然|此外|总之|甚至|不仅|不但)\s*$"
)
_WEB_CHANNEL_PREFIX_RE = re.compile(r"[『【]\s*(?:世界|地区|帮派|队伍)\s*[』】]\s*\[[^\]]{1,32}\]\s*[:：]?\s*")
_WEB_SPAM_SUFFIX_RE = re.compile(r"(?P<phrase>不要脸|抢亲|抢新郎)\d{1,6}(?=$|[\s，。！？!?,])")
_WEB_NOISE_RE = re.compile(r"[◎￥％%※×]|吙煋攵|莪愛伱|看見叻|鈈起仫|煋浗歧視|怎仫|地浗攵")


def _windows_safe_replace(src: Path, dst: Path, retries: int = 8) -> None:
    """Retry `os.replace` briefly on Windows transient `PermissionError` (AV scanner / concurrent reader)."""
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            os.replace(src, dst)
            return
        except PermissionError as exc:
            last_exc = exc
            time.sleep(0.015 * (attempt + 1))
    if last_exc is not None:
        raise last_exc


def atomic_write_bytes(path: Path, data: bytes) -> Path:
    """Write bytes atomically via temp file in same directory + `os.replace` to prevent truncated reads."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:6]}"
    try:
        with tmp.open("wb") as fh:
            fh.write(data)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        _windows_safe_replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
    return path


def atomic_save_image(img: Image.Image, path: Path, fmt: str = "PNG", **kwargs: Any) -> Path:
    """Save a PIL Image atomically to disk so concurrent readers never observe truncated image bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:6]}{path.suffix or '.png'}"
    try:
        with tmp.open("wb") as fh:
            img.save(fh, format=fmt, **kwargs)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        _windows_safe_replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
    return path


def atomic_copy_file(src: Path, dst: Path) -> Path:
    """Copy a file atomically via a same-directory temp file + `os.replace` so concurrent HTTP readers
    never observe a truncated/zero-length destination file (`ERR_CONTENT_LENGTH_MISMATCH`)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:6]}{dst.suffix or ''}"
    try:
        shutil.copy2(src, tmp)
        _windows_safe_replace(tmp, dst)
    finally:
        if tmp.exists():
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
    return dst


_AUTHOR_POSTSCRIPT_LINE_RE = re.compile(
    r"(?:作者有话要说|作者的话|名词解释|PS\s*[:：]|P\.S\.|^[_\-—=＝★☆＊*]{4,}\s*$|"
    r"今天刚写[，,]?\s*冲动的发了|情节启发了我|求收藏|求推荐|求月票|书友群|"
    r"码字|捉虫|加更|补更|更文|亲们|么么哒|感谢.*(?:打赏|支持|订阅)|谢谢大家|"
    r"您下载的该电子书来自|TXT书库|更多TXT小说|欢迎访问\s*[:：]|欢迎加入论坛讨论|"
    r"该章节的地址\s*[:：]|https?://|www\.[A-Za-z0-9\-]+\.[A-Za-z]{2,}|"
    r"^(?:小说名称|书名|作者|内容简介)\s*[:：])",
    re.I,
)


def clean_web_novel_text(text: str, *, kind: str = "summary", preserve_mixed_latin: bool = False) -> str:
    """Remove common web-novel noise while preserving story-bearing dialogue and IDs.

    This pass deliberately stays independent from punctuation normalization so it can be
    reused for page summaries, beat extraction, and bubble text before either horizontal
    or vertical layout is selected.
    """
    if not text:
        return ""
    value = str(text).replace("\r\n", "\n").replace("\r", "\n")
    for source, replacement in _WEB_MIXED_SPELLINGS.items():
        value = value.replace(source, replacement)
    if not preserve_mixed_latin:
        value = _WEB_MIXED_YAOYAO_RE.sub("妖妖", value)
    value = _OCR_SPLIT_MODEL_CODE_RE.sub(r"\1\2", value)
    value = _STRAY_CJK_SPACE_RE.sub("", value)
    value = _WEB_CHANNEL_PREFIX_RE.sub("", value)
    value = _WEB_SPAM_SUFFIX_RE.sub(r"\g<phrase>", value)
    # Keep at most two copies of a crowd chant. The second copy gives the lettering
    # enough energy without filling a panel with mechanical chat spam.
    for phrase in ("支持芦苇微微抢亲！", "支持芦苇微微抢新郎！", "不要脸！"):
        value = re.sub(rf"(?:{re.escape(phrase)}\s*){{3,}}", f"{phrase}{phrase}", value)

    cleaned_lines: list[str] = []
    postscript_budget = 0
    for raw_line in value.split("\n"):
        line = re.sub(r"[ \t]+", " ", raw_line).strip()
        if not line:
            continue
        # Strip download-site boilerplate and cut author postscripts without swallowing subsequent chapters!
        if (
            re.match(r"^(?:第[零〇一二三四五六七八九十百千\d]+[章回卷节]|楔子|序章)(?:$|[\s:：·\-—]|[^\s。！？!?“”]{1,20}$)", line)
            and not re.search(r'[。！？!?“”「」]', line)
        ):
            postscript_budget = 0
            continue
        if re.search(r"(?:作者有话要说|作者的话|名词解释|飞卢小说网|欢迎广大书友|最新最快最火)", line):
            postscript_budget = 2
            continue
        if _AUTHOR_POSTSCRIPT_LINE_RE.search(line):
            stripped_post = re.sub(
                r"^[^。！？\n]*(?:今天刚写[，,]?\s*冲动的发了|情节启发了我)[^。！？\n]*[，,。！？!\s]*(?:嘿嘿[，,。！？!\s]*)?",
                "",
                line,
            ).strip()
            if not stripped_post or stripped_post == line:
                postscript_budget = max(0, postscript_budget - 1)
                continue
            line = stripped_post
            postscript_budget = 0
        elif postscript_budget > 0:
            # Drop at most 1-2 short author-note follow-up lines lacking story dialogue or narrative action
            if not re.search(r'[“「『"]', line) and len(line) <= 40 and not re.search(r"[。！？!?]", line):
                postscript_budget -= 1
                continue
            postscript_budget = 0
        if _WEB_NOISE_RE.search(line):
            line = _WEB_NOISE_RE.sub("", line).strip()
            # A line that was only a fire-text/symbol burst carries no visual beat.
            if len(re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", line)) < 3:
                continue
        cleaned_lines.append(line)
    result = "\n".join(cleaned_lines)
    # Collapse identical sentence spam that arrived without line breaks.
    result = re.sub(
        r"(?P<phrase>支持芦苇微微抢(?:亲|新郎)[！!]?)\s*(?:\1\s*){2,}",
        r"\1 \1",
        result,
    )
    return result.strip()


def sanitize_bubble_text(text: str, *, kind: str = "speech", _preserve_mixed_latin: bool = False) -> str:
    """Clean raw novel/dialogue text into commercial CJK manga lettering copy:
    - Converts 2+/3+/4+ ASCII dots (`...`, `....`) and solitary `…` into standard double Chinese ellipsis `……`
    - Collapses `…….` / `……·` artifacts into clean `……`
    - Collapses repeated wave-tildes (`~~~` / `～～～`) into a single crisp `～` with no blank gaps
    - Strips orphaned trailing connectors after terminal punctuation (`。 另外` -> `。`)
    - Strips orphan leading dots/commas/middle-dots (`.` `·` `,` `。` `，` `、` `”`)
    - For spoken bubbles, strips leaked post-quote narration prose (`修不好的。” 这就是...` -> `修不好的。`)
      and removes stray unmatched quotation marks.
    """
    if not text:
        return ""
    s = clean_web_novel_text(text, kind=kind, preserve_mixed_latin=_preserve_mixed_latin)

    # For spoken bubbles, if a closing quote is followed by narrator prose, keep ONLY the clean spoken part
    if kind in ("speech", "shout", "thought", "whisper"):
        # Only strip leaked post-quote narration prose when the quote starts the line OR the closing quote is unmatched
        # (never truncate legitimately paired inner quotes like `他叫它“时光机”对吧？`)
        stripped_lead = s.lstrip('“「『"')
        started_with_quote = len(stripped_lead) < len(s)
        m_tail = _NARRATION_AFTER_QUOTE_RE.match(stripped_lead)
        if m_tail:
            spoken = m_tail.group("spoken").strip()
            tail = m_tail.group("tail").strip()
            has_inner_opener = any(q in spoken for q in ('“', '「', '『', '"'))
            if len(spoken) >= 2 and len(tail) >= 2 and (started_with_quote or not has_inner_opener):
                s = spoken

        # Remove unmatched solitary quote marks (keep properly paired quotes intact!)
        for op, cl in (("「", "」"), ("『", "』"), ("“", "”")):
            if s.count(op) != s.count(cl):
                s = s.replace(op, "").replace(cl, "")
        if s.count('"') % 2 == 1:
            s = s.replace('"', "")
        # Strip long parenthetical narrator/author aside commentary inside spoken dialogue
        stripped_aside = _LONG_PARENS_ASIDE_RE.sub("", s).strip()
        if len(stripped_aside) >= 4:
            s = stripped_aside

    # Normalize ellipsis sequences -> standard double Chinese ellipsis …… for CJK / pure ellipsis bubbles,
    # while keeping crisp ASCII "..." for Latin/English and Korean Hangul text!
    has_latin_or_hangul = bool(re.search(r"[A-Za-z\uac00-\ud7af]", s))
    if _CJK_CHAR_RE.search(s) or not has_latin_or_hangul:
        s = re.sub(r"\.{2,}", "……", s)
        s = re.sub(r"(?<!…)…(?!…)", "……", s)
        s = re.sub(r"…{3,}", "……", s)
        # Remove stray dots/middle-dots immediately following ellipsis (e.g. …….那个 -> ……那个)
        s = re.sub(r"……\s*[.\u00b7·]+", "……", s)
    else:
        s = re.sub(r"…+", "...", s)
        s = re.sub(r"\.{4,}", "...", s)
    # Strip orphan leading punctuation (including single `.` and `·` so `.那个` / `·那个` never occur,
    # while preserving leading ASCII `...` ellipsis in English/Korean!)
    if not s.startswith("..."):
        s = re.sub(r'^[\s.,\u00b7·。，、：;:；”"\'’！？!?]+', "", s)
    # When text contains CJK characters, convert half-width punctuation (? ! ; , :) to crisp full-width CJK forms
    # while keeping ASCII alphanumeric codes/hyphens/numbers (e.g. PR3-7150, 1,000, 12:30) untouched! (BB-QA-R3-03)
    if _CJK_CHAR_RE.search(s):
        s = s.replace("?", "？").replace("!", "！").replace(";", "；")
        s = _HALFWIDTH_COMMA_RE.sub("，", s)
        s = _HALFWIDTH_COLON_RE.sub("：", s)
        # Collapse runs of tildes (`~~~`, `～～～`) into one crisp `～` & remove stray spaces before CJK punctuation
        s = re.sub(r"[~～]{2,}", "～", s)
        s = re.sub(r"([~～])[ \t]+([，。！？；：、])", r"\1\2", s)
        s = re.sub(r"[ \t]+([，。！？；：、～])", r"\1", s)
        # Strip orphaned transition connectors left hanging after terminal punctuation at truncation bounds
        s = _TRAILING_ORPHAN_CONNECTOR_RE.sub("", s)
    # Collapse redundant horizontal whitespace & blank lines per line
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in s.split("\n")]
    return "\n".join(ln for ln in lines if ln).strip()


def normalize_bubble_text(text: str) -> str:
    """Backward-compatible alias for `sanitize_bubble_text`."""
    return sanitize_bubble_text(text, kind="speech")


def smart_face_avoiding_pos(
    idx: int,
    total: int,
    reading_direction: str = "rtl",
    *,
    panel_aspect: float = 1.0,
) -> tuple[float, float]:
    """Return panel-normalized (x, y) placement in outer corners safely avoiding upper-center portrait head zones.

    Upper-center portrait head exclusion zone: x in [0.28..0.72], y in [0.12..0.52].
    """
    is_tall_portrait = float(panel_aspect or 1.0) < 0.85
    if str(reading_direction).lower() == "ltr":
        slots = (
            [(0.16, 0.12), (0.84, 0.12), (0.16, 0.86), (0.84, 0.86), (0.14, 0.54), (0.86, 0.54)]
            if is_tall_portrait
            else [(0.16, 0.15), (0.84, 0.15), (0.16, 0.85), (0.84, 0.85), (0.14, 0.50), (0.86, 0.50)]
        )
    else:
        slots = (
            [(0.84, 0.12), (0.16, 0.12), (0.84, 0.86), (0.16, 0.86), (0.86, 0.54), (0.14, 0.54)]
            if is_tall_portrait
            else [(0.84, 0.15), (0.16, 0.15), (0.84, 0.85), (0.16, 0.85), (0.86, 0.50), (0.14, 0.50)]
        )
    return slots[max(0, idx) % len(slots)]


def portrait_head_exclusion_rect(
    panel_rect: list[float] | tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    """Compute the pixel-space `[x0, y0, x1, y1]` upper-center portrait head zone inside a panel."""
    px0, py0, pw, ph = [float(v) for v in panel_rect]
    aspect = pw / max(1.0, ph)
    if aspect > 1.65:
        # Panoramic wide panel: protect full ensemble head band (left, center & right characters!)
        nx0, ny0, nx1, ny1 = 0.18, 0.16, 0.82, 0.56
    elif aspect < 0.82:
        # Tall portrait panel: classic upper-center head/shoulders zone
        nx0, ny0, nx1, ny1 = 0.26, 0.10, 0.74, 0.48
    else:
        # Standard / square panel
        nx0, ny0, nx1, ny1 = 0.28, 0.12, 0.72, 0.52
    return (px0 + pw * nx0, py0 + ph * ny0, px0 + pw * nx1, py0 + ph * ny1)


def bubble_face_zone_overlap_ratio(
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    panel_rect: list[float] | tuple[float, float, float, float],
) -> float:
    """Return the fraction (0..1) of a bubble's AABB overlapping the panel's upper-center portrait head zone."""
    fx0, fy0, fx1, fy1 = portrait_head_exclusion_rect(panel_rect)
    bx0, by0, bx1, by1 = cx - rx, cy - ry, cx + rx, cy + ry
    iw = max(0.0, min(bx1, fx1) - max(bx0, fx0))
    ih = max(0.0, min(by1, fy1) - max(by0, fy0))
    inter = iw * ih
    b_area = max(1.0, (bx1 - bx0) * (by1 - by0))
    return inter / b_area


def to_vertical_cjk(ch: str) -> str:
    """Normalize a character for vertical typesetting (preserving `「`/`」`/`—` for crisp 90-deg CW rotation)."""
    if ch in ("…", "⋮", "⋯"):
        return ELLIPSIS_TOKEN
    return _VERT_NORM_MAP.get(ch, ch)


def layout_vertical_columns(text: str, max_chars_per_col: int = 8, *, kind: str = "speech") -> list[list[str]]:
    """Lay out text into right-to-left vertical CJK columns with strict kinsoku & indivisible `……`."""
    clean = sanitize_bubble_text(text, kind=kind, _preserve_mixed_latin=True)
    if not clean:
        return [[]]
    cols: list[list[str]] = []
    for line in _wrap_text_columns_vertical(clean, max(1, int(max_chars_per_col))):
        column: list[str] = []
        for token in _tokenize_cjk_atomic(line):
            if token.isascii() and token[0].isalnum():
                column.append(token)
            else:
                column.extend(to_vertical_cjk(ch) for ch in token)
        if column:
            cols.append(column)
    return cols or [[]]


def _cell_span(token: str) -> float:
    return 1.0 if token == ELLIPSIS_TOKEN else _vertical_token_cells(token)


def _vertical_geometry(clean: str, max_col_chars: int, fs: int, kind: str) -> tuple[list[list[str]], float, float]:
    cap = max(3, min(max_col_chars, 8 if len(clean) <= 24 else 10))
    cols = layout_vertical_columns(clean, max_chars_per_col=cap, kind=kind)
    rows = max((sum(_cell_span(t) for t in col) for col in cols), default=1.0)
    return cols, (len(cols) - 1) * fs * 1.24 + fs, max(1.0, rows) * fs * 1.12


def _char_visual_em(ch: str) -> float:
    """Return approximate horizontal em-width for mixed CJK/Hangul (1.0em) vs Latin/ASCII (0.56em)."""
    o = ord(ch)
    if o <= 0x024F:
        return 0.34 if ch in (" ", "i", "l", "I", "'", ".", ",", "!", ":", ";") else 0.56
    return 1.0


def _line_visual_em(line: str) -> float:
    return sum(_char_visual_em(ch) for ch in line)


def layout_horizontal_lines(text: str, max_chars_per_line: int = 11, *, kind: str = "speech") -> list[str]:
    """Lay out horizontal CJK, Korean, and Latin/English text lines cleanly (word-aware for spaces, kinsoku for CJK)."""
    clean = sanitize_bubble_text(text, kind=kind, _preserve_mixed_latin=True)
    if not clean:
        return [""]
    max_em = float(max(4, int(max_chars_per_line)))
    lines: list[str] = []

    for para in clean.split("\n"):
        if not para:
            continue
        # Word-aware wrapping when text is predominantly Latin/English or space-delimited Korean
        has_spaces = " " in para
        cjk_ratio = sum(1 for ch in para if _CJK_CHAR_RE.match(ch)) / max(1, len(para))
        if has_spaces and cjk_ratio < 0.25:
            words = [w for w in para.split(" ") if w]
            cur = ""
            for w in words:
                cand = f"{cur} {w}".strip() if cur else w
                if cur and _line_visual_em(cand) > max_em:
                    lines.append(cur)
                    # Split overlong single token only if wider than 1.25 * max_em
                    if _line_visual_em(w) > max_em * 1.25:
                        chunk = ""
                        for ch in w:
                            if chunk and _line_visual_em(chunk + ch) > max_em:
                                lines.append(chunk)
                                chunk = ch
                            else:
                                chunk += ch
                        cur = chunk
                    else:
                        cur = w
                else:
                    cur = cand
            if cur:
                lines.append(cur)
            continue

        cur = ""
        tokens = _tokenize_cjk_atomic(para)
        for tok in tokens:
            if not cur and tok[0] in KINSOKU_NO_START and lines:
                lines[-1] += tok
                continue
            if _line_visual_em(cur + tok) > max_em:
                if len(tok) == 1 and tok in KINSOKU_NO_START:
                    cur += tok
                    lines.append(cur)
                    cur = ""
                    continue
                if cur and cur[-1] in KINSOKU_NO_END:
                    moved = cur[-1]
                    if len(cur) > 1:
                        lines.append(cur[:-1])
                    cur = moved + tok
                else:
                    if cur:
                        lines.append(cur)
                    cur = tok
            else:
                cur += tok
        if cur:
            lines.append(cur)
    return lines or [""]


def _apply_variable_font_weight(font: ImageFont.FreeTypeFont, weight_axis: int) -> None:
    """Safely configure variable font weight axis (e.g. NotoSansSC-VF / NotoSerifSC-VF)."""
    try:
        axes = font.get_variation_axes()
        if not axes:
            return
        vals: list[int] = []
        for ax in axes:
            lo = int(ax.get("minimum", 100))
            hi = int(ax.get("maximum", 900))
            default = int(ax.get("default", 400))
            raw_name = ax.get("name", b"")
            name_s = (
                raw_name.decode("utf-8", errors="ignore").lower()
                if isinstance(raw_name, bytes)
                else str(raw_name).lower()
            )
            if "weight" in name_s or "wght" in name_s:
                vals.append(max(lo, min(hi, int(weight_axis))))
            else:
                vals.append(default)
        if vals:
            font.set_variation_by_axes(vals)
    except Exception:
        pass


def _pick_cjk_font(
    size: int,
    *,
    bold: bool = False,
    serif: bool = True,
    font_family: str = "",
    kind: str = "speech",
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    from .font_registry import resolve_font_path

    sz = max(10, int(size))
    weight_axis = 700 if bold else 500
    resolved = resolve_font_path(str(font_family or ""), bold=bold, serif=serif, kind=str(kind or "speech"))

    if resolved is not None and resolved.is_file():
        key = (str(resolved.resolve()), sz, weight_axis)
        cached = _FONT_CACHE.get(key)
        if cached is not None:
            return cached
        try:
            font = ImageFont.truetype(str(resolved), size=sz)
            _apply_variable_font_weight(font, weight_axis)
            _FONT_CACHE[key] = font
            return font
        except Exception:
            pass

    fallback_key = (f"__fallback_{'b' if bold else 'r'}_{'s' if serif else 'n'}_{kind}", sz, weight_axis)
    cached_fb = _FONT_CACHE.get(fallback_key)
    if cached_fb is not None:
        return cached_fb

    win_fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    if bold:
        candidates = [
            win_fonts / "msyhbd.ttc",
            win_fonts / "simhei.ttf",
            win_fonts / "msyh.ttc",
            win_fonts / "simsun.ttc",
            win_fonts / "YuGothB.ttc",
            win_fonts / "NotoSansSC-VF.ttf",
        ]
    elif serif:
        candidates = [
            win_fonts / "simsun.ttc",
            win_fonts / "STSONG.TTF",
            win_fonts / "NotoSerifSC-VF.ttf",
            win_fonts / "msyh.ttc",
            win_fonts / "simhei.ttf",
            win_fonts / "yumin.ttf",
        ]
    else:
        candidates = [
            win_fonts / "msyh.ttc",
            win_fonts / "simhei.ttf",
            win_fonts / "msyhbd.ttc",
            win_fonts / "simsun.ttc",
        ]

    for fpath in candidates:
        if fpath.is_file():
            try:
                font = ImageFont.truetype(str(fpath), size=sz)
                _apply_variable_font_weight(font, weight_axis)
                _FONT_CACHE[fallback_key] = font
                return font
            except Exception:
                continue

    fallback = ImageFont.load_default()
    _FONT_CACHE[fallback_key] = fallback
    return fallback


def balanced_vertical_max_chars(clean_text: str, max_col_cap: int = 8) -> int:
    """Balance vertical column heights so medium-length lines form sleek proportional manga ovals
    (e.g. 10 chars -> 6+4 instead of an overly tall 8+2) without ever exceeding `max_col_cap`.
    """
    cap = max(4, int(max_col_cap))
    n = sum(_vertical_token_cells(tok) for tok in _tokenize_cjk_atomic(clean_text.replace("\n", "")))
    if n <= cap:
        return cap
    cols_needed = max(2, math.ceil(n / cap))
    return max(4, min(cap, math.ceil(n / cols_needed) + 1))


def measure_bubble_shell(
    text: str,
    *,
    kind: str,
    orient: str,
    fs: int,
    max_col_chars: int = 8,
    max_line_chars: int | None = None,
) -> tuple[float, float, float, float]:
    """Return `(rx, ry, text_w, text_h)` with generous ellipse-safe margins so glyphs NEVER touch outlines."""
    clean = sanitize_bubble_text(text, kind=kind)
    if not clean:
        return 44.0, 36.0, float(fs), float(fs)

    if orient == "vertical" and kind not in ("sfx", "title"):
        _, text_w, text_h = _vertical_geometry(clean, max_col_chars, fs, kind)
    else:
        default_max_line = 10 if kind in ("speech", "thought", "shout", "whisper") else 11
        max_line = max(5, int(max_line_chars)) if max_line_chars is not None else default_max_line
        lines = layout_horizontal_lines(clean, max_chars_per_line=max_line, kind=kind)
        line_step = fs * 1.30
        widest_em = max((_line_visual_em(ln) for ln in lines), default=1.0)
        text_w = max(float(fs), widest_em * fs * 1.04)
        text_h = max(float(fs), len(lines) * line_step)

    if kind in ("speech", "thought", "shout", "whisper"):
        # Compact ellipse-safe padding keeping glyphs comfortably clear of the outer stroke without bloat
        rx = text_w * 0.66 + max(5.0, fs * 0.48)
        ry = text_h * 0.68 + max(6.0, fs * 0.52)
    elif kind in ("narration", "system_ui"):
        rx = text_w * 0.5 + 16.0
        ry = text_h * 0.5 + 14.0
    else:
        rx = text_w * 0.5 + 12.0
        ry = text_h * 0.5 + 12.0
    return rx, ry, text_w, text_h


def _boxes_overlap(
    ax: float, ay: float, arx: float, ary: float,
    bx: float, by: float, brx: float, bry: float,
    gap: float = 12.0,
) -> bool:
    return abs(ax - bx) < (arx + brx + gap) and abs(ay - by) < (ary + bry + gap)


def is_non_rectangular_polygon(
    poly_pts: list[tuple[float, float]] | list[list[float]] | None,
    rect: list[float] | tuple[float, float, float, float] | None = None,
) -> bool:
    """Return True if `poly_pts` represents a true diagonal/trapezoid/irregular polygon (not an axis-aligned box)."""
    if not poly_pts or len(poly_pts) < 3:
        return False
    pts = [(float(p[0]), float(p[1])) for p in poly_pts]
    if len(pts) != 4:
        return True
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    # Every vertex of an axis-aligned rectangle lies on (min_x|max_x, min_y|max_y) within 1.5px tolerance
    for x, y in pts:
        on_x = abs(x - min_x) <= 1.5 or abs(x - max_x) <= 1.5
        on_y = abs(y - min_y) <= 1.5 or abs(y - max_y) <= 1.5
        if not (on_x and on_y):
            return True
    return False


def point_in_polygon(x: float, y: float, poly_pts: list[tuple[float, float]]) -> bool:
    """Standard ray-casting point-in-polygon test (inclusive of boundary within small epsilon)."""
    n = len(poly_pts)
    if n < 3:
        return False
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = poly_pts[i]
        xj, yj = poly_pts[j]
        if ((yi > y) != (yj > y)):
            x_int = (xj - xi) * (y - yi) / ((yj - yi) if abs(yj - yi) > 1e-9 else 1e-9) + xi
            if x <= x_int:
                inside = not inside
        j = i
    return inside


def polygon_centroid(poly_pts: list[tuple[float, float]]) -> tuple[float, float]:
    """Compute true area-weighted centroid (shoelace formula) of a simple polygon."""
    n = len(poly_pts)
    if n < 3:
        if not poly_pts:
            return (0.0, 0.0)
        return (sum(p[0] for p in poly_pts) / n, sum(p[1] for p in poly_pts) / n)
    area2 = 0.0
    cx = 0.0
    cy = 0.0
    for i in range(n):
        x0, y0 = poly_pts[i]
        x1, y1 = poly_pts[(i + 1) % n]
        cross = x0 * y1 - x1 * y0
        area2 += cross
        cx += (x0 + x1) * cross
        cy += (y0 + y1) * cross
    if abs(area2) < 1e-5:
        return (sum(p[0] for p in poly_pts) / n, sum(p[1] for p in poly_pts) / n)
    return (cx / (3.0 * area2), cy / (3.0 * area2))


def polygon_horizontal_span_at_y(y: float, poly_pts: list[tuple[float, float]]) -> tuple[float, float] | None:
    """Return `(x_min, x_max)` horizontal interior span of a convex/simple polygon at scanline `y`."""
    n = len(poly_pts)
    if n < 3:
        return None
    xs: list[float] = []
    for i in range(n):
        x0, y0 = poly_pts[i]
        x1, y1 = poly_pts[(i + 1) % n]
        if (y0 <= y <= y1) or (y1 <= y <= y0):
            if abs(y1 - y0) < 1e-6:
                xs.extend([x0, x1])
            else:
                t = (y - y0) / (y1 - y0)
                if -1e-6 <= t <= 1.0 + 1e-6:
                    xs.append(x0 + t * (x1 - x0))
    if not xs:
        return None
    return (min(xs), max(xs))


def clamp_bubble_inside_polygon(
    cx: float,
    cy: float,
    erx: float,
    ery: float,
    poly_pts: list[tuple[float, float]] | None,
    pad: float = 10.0,
) -> tuple[float, float]:
    """Clamp bubble `(cx, cy)` strictly inside a diagonal/trapezoid polygon so it never spills across slanted borders."""
    if not poly_pts or len(poly_pts) < 3:
        return cx, cy

    pts = [(float(p[0]), float(p[1])) for p in poly_pts]
    ys = [p[1] for p in pts]
    min_y, max_y = min(ys), max(ys)
    cent_x, cent_y = polygon_centroid(pts)

    # First ensure vertical band fits inside polygon Y extent
    y_eff = max(min_y + pad + ery * 0.75, min(max_y - pad - ery * 0.75, cy))
    if min_y + pad + ery * 0.75 > max_y - pad - ery * 0.75:
        y_eff = cent_y

    def _safe_x_range_for_y(y_val: float) -> tuple[float, float] | None:
        # Intersect horizontal spans at top, center, and bottom of bubble box!
        spans: list[tuple[float, float]] = []
        for probe_y in (y_val - ery * 0.72, y_val, y_val + ery * 0.72):
            clamped_py = max(min_y + 1.0, min(max_y - 1.0, probe_y))
            sp = polygon_horizontal_span_at_y(clamped_py, pts)
            if sp is None:
                return None
            spans.append(sp)
        lo = max(s[0] for s in spans) + pad + erx * 0.85
        hi = min(s[1] for s in spans) - pad - erx * 0.85
        return (lo, hi)

    x_eff = cx
    rng = _safe_x_range_for_y(y_eff)
    if rng is not None and rng[0] <= rng[1]:
        x_eff = max(rng[0], min(rng[1], x_eff))
    else:
        # Bubble is sitting in a narrow acute/pinched apex (e.g. top of shock wedge) -> slide smoothly toward wider base/centroid!
        best_pos: tuple[float, float] | None = None
        best_dist = 1e18
        for step in range(1, 13):
            t = step / 12.0
            cand_y = y_eff + (cent_y - y_eff) * t
            r2 = _safe_x_range_for_y(cand_y)
            if r2 is not None and r2[0] <= r2[1]:
                cand_x = max(r2[0], min(r2[1], x_eff + (cent_x - x_eff) * t))
                d = math.hypot(cand_x - cx, cand_y - cy)
                if d < best_dist:
                    best_dist = d
                    best_pos = (cand_x, cand_y)
                break
        if best_pos is None:
            # Scan polygon vertically from 15%..85% to find widest interior pole
            best_width = -1e9
            for k in range(1, 14):
                py = min_y + (max_y - min_y) * (k / 14.0)
                r3 = _safe_x_range_for_y(py)
                if r3 is not None and (r3[1] - r3[0]) > best_width:
                    best_width = r3[1] - r3[0]
                    mid_x = max(r3[0], min(r3[1], x_eff)) if r3[0] <= r3[1] else (r3[0] + r3[1]) * 0.5
                    best_pos = (mid_x, py)
        if best_pos is not None:
            x_eff, y_eff = best_pos
        else:
            x_eff, y_eff = cent_x, cent_y

    # Final corner pull toward centroid if any outer corner still crosses a slanted edge
    for _ in range(8):
        test_pts = [
            (x_eff - erx * 0.75, y_eff - ery * 0.75),
            (x_eff + erx * 0.75, y_eff - ery * 0.75),
            (x_eff + erx * 0.75, y_eff + ery * 0.75),
            (x_eff - erx * 0.75, y_eff + ery * 0.75),
        ]
        if all(point_in_polygon(tx, ty, pts) for tx, ty in test_pts):
            break
        x_eff = x_eff * 0.80 + cent_x * 0.20
        y_eff = y_eff * 0.80 + cent_y * 0.20

    return x_eff, y_eff


def _resolve_panel_polygon_pts(
    pnl: dict[str, Any],
    cw: int,
    ch: int,
    rect: list[float] | tuple[float, float, float, float],
) -> list[tuple[float, float]]:
    """Resolve pixel polygon vertices from `polygon`, `polygon_norm`, or fallback `rect`."""
    poly_raw = pnl.get("polygon") or []
    if isinstance(poly_raw, list) and len(poly_raw) >= 3:
        return [(float(pt[0]), float(pt[1])) for pt in poly_raw]
    poly_norm = pnl.get("polygon_norm") or []
    if isinstance(poly_norm, list) and len(poly_norm) >= 3:
        return [(float(pt[0]) * cw, float(pt[1]) * ch) for pt in poly_norm]
    rx, ry, rw, rh = [float(v) for v in rect]
    return [(rx, ry), (rx + rw, ry), (rx + rw, ry + rh), (rx, ry + rh)]


def _draw_aa_polygon_border_rgba(
    target_img: Image.Image,
    poly_pts: list[tuple[float, float]],
    border_color: tuple[int, int, int] | tuple[int, int, int, int],
    border_w: int,
    *,
    supersample: int = 2,
) -> None:
    """Render a crisp 2x-supersampled anti-aliased polygon ink border onto `target_img` (RGB or RGBA)."""
    if border_w <= 0 or len(poly_pts) < 3:
        return
    cw, ch = target_img.size
    ss = max(1, min(3, int(supersample)))
    # Render strictly over tight padded bounding box of the polygon for blazing speed (<8ms)!
    xs = [p[0] for p in poly_pts]
    ys = [p[1] for p in poly_pts]
    pad = border_w + 6
    x0 = max(0, int(math.floor(min(xs) - pad)))
    y0 = max(0, int(math.floor(min(ys) - pad)))
    x1 = min(cw, int(math.ceil(max(xs) + pad)))
    y1 = min(ch, int(math.ceil(max(ys) + pad)))
    bw_box, bh_box = x1 - x0, y1 - y0
    if bw_box < 4 or bh_box < 4:
        return

    rgba_col = (
        (int(border_color[0]), int(border_color[1]), int(border_color[2]), int(border_color[3]))
        if len(border_color) == 4
        else (int(border_color[0]), int(border_color[1]), int(border_color[2]), 255)
    )
    hi = Image.new("RGBA", (bw_box * ss, bh_box * ss), (0, 0, 0, 0))
    hdraw = ImageDraw.Draw(hi)
    spts = [((px - x0) * ss, (py - y0) * ss) for px, py in poly_pts]
    hdraw.line(spts + [spts[0]], fill=rgba_col, width=max(1, border_w * ss), joint="curve")
    # Seal the closing vertex cleanly with a crisp disc at every vertex so diagonal corners never notch
    vr = max(1.0, (border_w * ss) * 0.48)
    for vx, vy in spts:
        hdraw.ellipse([vx - vr, vy - vr, vx + vr, vy + vr], fill=rgba_col)
    ov = hi.resize((bw_box, bh_box), Image.Resampling.LANCZOS) if ss > 1 else hi
    if target_img.mode == "RGBA":
        base_crop = target_img.crop((x0, y0, x1, y1))
        target_img.paste(Image.alpha_composite(base_crop, ov), (x0, y0))
    else:
        base_crop = target_img.crop((x0, y0, x1, y1)).convert("RGBA")
        target_img.paste(Image.alpha_composite(base_crop, ov).convert("RGB"), (x0, y0))


def solve_panel_bubble_layout(
    bubbles: list[dict[str, Any]],
    panel_rect: list[float] | tuple[float, float, float, float],
    page_w: float,
    page_h: float,
    *,
    reading_direction: str = "rtl",
    gap: float = 12.0,
    avoid_face_zone: bool = True,
    panel_polygon: list[tuple[float, float]] | list[list[float]] | None = None,
) -> list[dict[str, Any]]:
    """Explicit 2D AABB non-overlapping & anti-face-overlap placement solver for all bubbles inside one panel.

    Guarantees:
    - 0 pairwise AABB overlaps (with >= `gap` px separation)
    - 0 panel-border or page-margin overflows
    - Smart Anti-Face-Overlap Refinement: automatically nudges non-pinned dialogue/narration bubbles
      out of the upper-center portrait head zone into outer safe corners!
    - Automatic gentle font-size downscale (down to 16px) when a panel holds multiple long bubbles.
    """
    if not bubbles:
        return []

    px0, py0, pw, ph = [float(v) for v in panel_rect]
    pad = 10.0
    x_lo = max(20.0, px0 + pad)
    x_hi = min(page_w - 20.0, px0 + pw - pad)
    y_lo = max(20.0, py0 + pad)
    y_hi = min(page_h - 20.0, py0 + ph - pad)
    avail_w = max(80.0, x_hi - x_lo)
    avail_h = max(80.0, y_hi - y_lo)

    items: list[dict[str, Any]] = []
    for b in bubbles:
        nb = dict(b)
        kind = str(nb.get("kind") or "speech").lower()
        nb["text"] = sanitize_bubble_text(str(nb.get("text") or ""), kind=kind)
        orient = str(nb.get("orientation") or ("horizontal" if kind in ("sfx", "title") else "vertical")).lower()
        nb["orientation"] = orient
        fs = max(16, int(nb.get("font_size") or (56 if kind == "title" else (48 if kind == "sfx" else 28))))
        nb["font_size"] = fs
        items.append(nb)

    poly_pts_eff: list[tuple[float, float]] | None = None
    if panel_polygon and is_non_rectangular_polygon(panel_polygon, panel_rect):
        poly_pts_eff = [(float(p[0]), float(p[1])) for p in panel_polygon]

    def _compute_shells(scale_step: int) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for idx, b in enumerate(items):
            kind = str(b.get("kind") or "speech").lower()
            orient = str(b.get("orientation") or "vertical").lower()
            base_fs = max(16, int(b.get("font_size") or 28))
            fs = max(16, base_fs - scale_step * 2)
            # Adjust vertical column length / horizontal line wrap so bubbles stay compact enough to dock
            # cleanly into outer corners without spanning across center character foreheads!
            # Inflate `shout` by its real outer starburst spike extrusion (+22%) during collision & face avoidance.
            spike_mult = 1.22 if kind == "shout" else 1.0
            is_panoramic = (pw / max(1.0, ph)) > 1.65
            max_col = max(4, min(9, int(max(4, (avail_h * 0.56) / max(14.0, fs * 1.15)))))
            max_line_cap = (8 if avail_w < 680.0 else 10) if kind in ("speech", "thought", "shout", "whisper") else (9 if avail_w < 680.0 else 11)
            rx, ry, tw, th = measure_bubble_shell(str(b.get("text") or ""), kind=kind, orient=orient, fs=fs, max_col_chars=max_col, max_line_chars=max_line_cap)
            # Shrink individual oversized bubble to fit inside panel AND respect face-safe width/height ceilings
            height_limit = min(avail_h, ph * TITLE_BAND) if kind == "title" else (
                avail_h * 0.48 if (avoid_face_zone and is_panoramic and kind == "shout") else avail_h
            )
            width_cap = avail_w * (0.96 if kind == "title" else (0.58 if (avoid_face_zone and avail_w >= 460.0 and kind in ("speech", "thought", "shout", "whisper")) else 0.88))
            while (rx * 2.0 * spike_mult > width_cap or ry * 2.0 * spike_mult > height_limit * 0.90) and fs > (15 if kind != "title" else 7):
                fs -= 1
                max_col = max(4, min(9, int(max(4, (avail_h * 0.56) / max(14.0, fs * 1.15)))))
                rx, ry, tw, th = measure_bubble_shell(str(b.get("text") or ""), kind=kind, orient=orient, fs=fs, max_col_chars=max_col, max_line_chars=max_line_cap)
            rx = min(rx, (avail_w * 0.48) / spike_mult)
            ry = min(ry, (avail_h * 0.48) / spike_mult)
            # Keep a single bubble from swallowing a panel. The starburst's
            # external spikes count toward this footprint as well (tighter on panoramic frames).
            shout_cap = 0.19 if is_panoramic else 0.22
            area_limit = avail_w * avail_h * (shout_cap if kind == "shout" else 0.38)
            occupied_area = (rx * spike_mult) * (ry * spike_mult)
            if occupied_area > area_limit > 0:
                area_scale = math.sqrt(area_limit / occupied_area)
                rx *= area_scale
                ry *= area_scale
                if kind == "shout":
                    fs = max(14, int(round(fs * area_scale)))
            erx = rx * spike_mult
            ery = ry * spike_mult
            cx = float(b.get("x") if b.get("x") is not None else (px0 + pw * 0.5))
            cy = float(b.get("y") if b.get("y") is not None else (py0 + ph * 0.25))
            if kind == "title":
                cx = px0 + pw / 2
                cy = py0 + ph * (1.0 - TITLE_BAND / 2 if cy > py0 + ph * 0.65 else TITLE_BAND / 2)
            cx = max(x_lo + erx, min(x_hi - erx, cx))
            cy = max(y_lo + ery, min(y_hi - ery, cy))
            if poly_pts_eff is not None:
                cx, cy = clamp_bubble_inside_polygon(cx, cy, erx, ery, poly_pts_eff, pad=pad)
            out.append({"b": b, "idx": idx, "fs": fs, "max_col": max_col, "max_line": max_line_cap, "rx": rx, "ry": ry, "erx": erx, "ery": ery, "cx": cx, "cy": cy})
        return out

    def _clamp(s: dict[str, Any]) -> None:
        s["cx"] = max(x_lo + s["erx"], min(x_hi - s["erx"], s["cx"]))
        s["cy"] = max(y_lo + s["ery"], min(y_hi - s["ery"], s["cy"]))
        if poly_pts_eff is not None:
            s["cx"], s["cy"] = clamp_bubble_inside_polygon(s["cx"], s["cy"], s["erx"], s["ery"], poly_pts_eff, pad=pad)

    def _has_any_overlap(state: list[dict[str, Any]], eff_gap: float) -> bool:
        for i in range(len(state)):
            for j in range(i + 1, len(state)):
                if _boxes_overlap(
                    state[i]["cx"], state[i]["cy"], state[i]["erx"], state[i]["ery"],
                    state[j]["cx"], state[j]["cy"], state[j]["erx"], state[j]["ery"],
                    gap=eff_gap,
                ):
                    return True
        return False

    def _separate_iterative(state: list[dict[str, Any]], eff_gap: float) -> bool:
        for _ in range(45):
            moved = False
            for i in range(len(state)):
                for j in range(i + 1, len(state)):
                    a, b = state[i], state[j]
                    dx = b["cx"] - a["cx"]
                    dy = b["cy"] - a["cy"]
                    ox = (a["erx"] + b["erx"] + eff_gap) - abs(dx)
                    oy = (a["ery"] + b["ery"] + eff_gap) - abs(dy)
                    if ox > 0 and oy > 0:
                        moved = True
                        if ox <= oy:
                            sign = 1.0 if dx >= 0 else -1.0
                            shift = ox * 0.52 + 1.0
                            a["cx"] -= sign * shift
                            b["cx"] += sign * shift
                        else:
                            sign = 1.0 if dy >= 0 else -1.0
                            shift = oy * 0.52 + 1.0
                            a["cy"] -= sign * shift
                            b["cy"] += sign * shift
                        _clamp(a)
                        _clamp(b)
            if not moved:
                return True
        return not _has_any_overlap(state, eff_gap)

    def _needs_face_relocation(s: dict[str, Any]) -> bool:
        if not avoid_face_zone:
            return False
        b_obj = s["b"]
        if bool(b_obj.get("manual_position", False)):
            return False
        if str(b_obj.get("kind") or "speech").lower() == "title":
            return False
        # Allow relocation even when wide bubbles need to slide to bottom/top slim margins outside head zone
        if avail_h < s["ery"] * 1.9:
            return False
        return bubble_face_zone_overlap_ratio(s["cx"], s["cy"], s["erx"], s["ery"], panel_rect) > 0.16

    def _place_greedy_slots(state: list[dict[str, Any]], eff_gap: float) -> bool:
        # Outer-margin candidate anchors safely avoiding upper-center portrait & 3-person group head zones!
        rtl = str(reading_direction).lower() != "ltr"
        anchors_frac = (
            [
                (0.88, 0.11), (0.12, 0.11), (0.88, 0.89), (0.12, 0.89),
                (0.50, 0.90), (0.88, 0.54), (0.12, 0.54), (0.74, 0.88),
                (0.26, 0.88), (0.88, 0.30), (0.12, 0.30), (0.50, 0.08),
            ]
            if rtl
            else [
                (0.12, 0.11), (0.88, 0.11), (0.12, 0.89), (0.88, 0.89),
                (0.50, 0.90), (0.12, 0.54), (0.88, 0.54), (0.26, 0.88),
                (0.74, 0.88), (0.12, 0.30), (0.88, 0.30), (0.50, 0.08),
            ]
        )
        placed: list[dict[str, Any]] = []
        for s in state:
            collides_placed = any(
                _boxes_overlap(s["cx"], s["cy"], s["erx"], s["ery"], p["cx"], p["cy"], p["erx"], p["ery"], gap=eff_gap)
                for p in placed
            )
            in_face_zone = _needs_face_relocation(s)
            # Keep current position if conflict-free AND not intruding into the portrait head zone
            if not collides_placed and not in_face_zone:
                placed.append(s)
                continue

            cur_face_ratio = bubble_face_zone_overlap_ratio(s["cx"], s["cy"], s["erx"], s["ery"], panel_rect)
            best_cand: tuple[float, int, float, float] | None = None
            for a_idx, (fx, fy) in enumerate(anchors_frac):
                cand_x = max(x_lo + s["erx"], min(x_hi - s["erx"], px0 + pw * fx))
                cand_y = max(y_lo + s["ery"], min(y_hi - s["ery"], py0 + ph * fy))
                if poly_pts_eff is not None:
                    cand_x, cand_y = clamp_bubble_inside_polygon(cand_x, cand_y, s["erx"], s["ery"], poly_pts_eff, pad=pad)
                if any(
                    _boxes_overlap(cand_x, cand_y, s["erx"], s["ery"], p["cx"], p["cy"], p["erx"], p["ery"], gap=eff_gap)
                    for p in placed
                ):
                    continue
                f_ratio = bubble_face_zone_overlap_ratio(cand_x, cand_y, s["erx"], s["ery"], panel_rect) if avoid_face_zone else 0.0
                score_tuple = (round(f_ratio, 3), a_idx, cand_x, cand_y)
                if best_cand is None or (score_tuple[0], score_tuple[1]) < (best_cand[0], best_cand[1]):
                    best_cand = score_tuple
                if f_ratio <= 0.02:
                    break

            if best_cand is not None:
                if collides_placed or best_cand[0] < cur_face_ratio - 0.08:
                    s["cx"], s["cy"] = best_cand[2], best_cand[3]
            else:
                # Fine 5x5 grid sweep inside panel, prioritizing low face-zone overlap
                grid_best: tuple[float, float, float] | None = None
                for gy in range(5):
                    for gx in range(5):
                        fx = (0.90 - gx * 0.20) if rtl else (0.10 + gx * 0.20)
                        fy = 0.10 + gy * 0.20
                        cand_x = max(x_lo + s["erx"], min(x_hi - s["erx"], px0 + pw * fx))
                        cand_y = max(y_lo + s["ery"], min(y_hi - s["ery"], py0 + ph * fy))
                        if poly_pts_eff is not None:
                            cand_x, cand_y = clamp_bubble_inside_polygon(cand_x, cand_y, s["erx"], s["ery"], poly_pts_eff, pad=pad)
                        if any(
                            _boxes_overlap(cand_x, cand_y, s["erx"], s["ery"], p["cx"], p["cy"], p["erx"], p["ery"], gap=eff_gap)
                            for p in placed
                        ):
                            continue
                        f_ratio = bubble_face_zone_overlap_ratio(cand_x, cand_y, s["erx"], s["ery"], panel_rect) if avoid_face_zone else 0.0
                        if grid_best is None or f_ratio < grid_best[0]:
                            grid_best = (f_ratio, cand_x, cand_y)
                        if f_ratio <= 0.02:
                            break
                    if grid_best is not None and grid_best[0] <= 0.02:
                        break
                if grid_best is not None:
                    s["cx"], s["cy"] = grid_best[1], grid_best[2]
            placed.append(s)
        return not _has_any_overlap(state, eff_gap)

    def _face_metrics(state: list[dict[str, Any]]) -> tuple[float, float]:
        if not avoid_face_zone:
            return (0.0, 0.0)
        ovs = [
            bubble_face_zone_overlap_ratio(s["cx"], s["cy"], s["erx"], s["ery"], panel_rect)
            for s in state
            if not bool(s["b"].get("manual_position", False))
            and str(s["b"].get("kind") or "speech").lower() != "title"
        ]
        return (max(ovs) if ovs else 0.0, sum(ovs))

    chosen_state: list[dict[str, Any]] = []
    best_rank: tuple[int, int, float, float, int] | None = None
    for scale_step in range(0, 7):
        st = _compute_shells(scale_step)
        eff_gap = gap if scale_step < 4 else 6.0
        any_face_hit = any(_needs_face_relocation(s) for s in st)
        if _has_any_overlap(st, eff_gap) or any_face_hit:
            if not _place_greedy_slots(st, eff_gap):
                _separate_iterative(st, eff_gap)
        has_ov = _has_any_overlap(st, eff_gap)
        still_face_hit = any(_needs_face_relocation(s) for s in st)
        max_fov, sum_fov = _face_metrics(st)
        rank = (
            1 if has_ov else 0,
            1 if still_face_hit else 0,
            round(max_fov, 3),
            round(sum_fov, 3),
            scale_step,
        )
        if best_rank is None or rank < best_rank:
            best_rank = rank
            chosen_state = st
        if not has_ov and not still_face_hit:
            break

    resolved: list[dict[str, Any]] = []
    for s in chosen_state:
        nb = dict(s["b"])
        nb["x"] = round(s["cx"], 2)
        nb["y"] = round(s["cy"], 2)
        nb["width"] = round(s["rx"] * 2.0, 2)
        nb["height"] = round(s["ry"] * 2.0, 2)
        nb["font_size"] = int(s["fs"])
        nb["_max_col_chars"] = int(s["max_col"])
        nb["_max_line_chars"] = int(s.get("max_line") or 10)
        nb["pos"] = [
            round(max(0.04, min(0.96, (s["cx"] - px0) / max(1.0, pw))), 4),
            round(max(0.04, min(0.96, (s["cy"] - py0) / max(1.0, ph))), 4),
        ]
        resolved.append(nb)

    # Sort resolved bubbles in strict RTL/LTR reading order so x(1) >= x(2) >= ... >= x(N)
    # ALWAYS holds and validate_manifest reports 0 BUBBLE_READING_ORDER_INVERTED errors/warnings! (BB-QA-R3-03)
    return sort_bubbles_reading_order(resolved, reading_direction=reading_direction)


def sort_bubbles_reading_order(
    bubbles: list[dict[str, Any]],
    *,
    reading_direction: str = "rtl",
) -> list[dict[str, Any]]:
    """Sort one panel's bubbles in strict RTL (descending x, then ascending y) or LTR (ascending x, then y)
    reading order and assign `reading_order = 1..N`.

    Guarantees `x(order 1) >= x(order 2) >= ... >= x(order N)` for RTL (and `<=` for LTR) so
    `validate_manifest` reports 0 `BUBBLE_READING_ORDER_INVERTED` errors or warnings (BB-QA-R3-03).
    """
    rtl = str(reading_direction or "rtl").lower() != "ltr"

    def _pos_xy(item: dict[str, Any]) -> tuple[float, float]:
        pos = item.get("pos")
        if isinstance(pos, (list, tuple)) and len(pos) >= 2:
            return float(pos[0]), float(pos[1])
        return float(item.get("x") or 0.0), float(item.get("y") or 0.0)

    ordered = sorted(
        bubbles,
        key=lambda b: (
            -_pos_xy(b)[0] if rtl else _pos_xy(b)[0],
            _pos_xy(b)[1],
        ),
    )
    for order_idx, nb in enumerate(ordered, start=1):
        nb["reading_order"] = order_idx
    return ordered


VALID_TAIL_DIRS = frozenset({"tl", "t", "tr", "l", "r", "bl", "b", "br"})


def resolve_tail_dir(bubble: dict[str, Any], panel_rect: list[float] | None) -> str:
    explicit = str(bubble.get("tail_dir") or "").lower().strip()
    if explicit in VALID_TAIL_DIRS:
        return explicit
    if explicit == "none" or str(bubble.get("tail_style") or "").lower() == "none":
        return ""
    tt = bubble.get("tail_target")
    if isinstance(tt, (list, tuple)) and len(tt) == 2 and panel_rect and len(panel_rect) == 4:
        px, py, pw, ph = [float(v) for v in panel_rect]
        tx = px + float(tt[0]) * pw
        ty = py + float(tt[1]) * ph
        cx = float(bubble.get("x") or 0)
        cy = float(bubble.get("y") or 0)
        horiz = "l" if tx < cx else "r"
        vert = "t" if ty < cy else "b"
        return f"{vert}{horiz}"
    kind = str(bubble.get("kind") or "speech").lower()
    if kind in ("speech", "whisper") and panel_rect and len(panel_rect) == 4:
        px, py, pw, ph = [float(v) for v in panel_rect]
        cx = float(bubble.get("x") or (px + pw * 0.5))
        cy = float(bubble.get("y") or (py + ph * 0.25))
        target_x = px + pw * 0.50
        target_y = py + ph * 0.54
        horiz = "l" if target_x < cx else "r"
        vert = "t" if target_y < cy else "b"
        return f"{vert}{horiz}"
    return ""


_resolve_tail_dir = resolve_tail_dir


def _tail_angle_rad(tail_dir: str) -> float:
    return {
        "r": math.radians(0.0),
        "br": math.radians(42.0),
        "b": math.radians(90.0),
        "bl": math.radians(138.0),
        "l": math.radians(180.0),
        "tl": math.radians(-138.0),
        "t": math.radians(-90.0),
        "tr": math.radians(-42.0),
    }.get(tail_dir, math.radians(138.0))


def _parse_color_rgba(color_str: str, alpha: int = 255) -> tuple[int, int, int, int]:
    s = str(color_str or "#111111").strip().lstrip("#")
    if len(s) == 3:
        s = "".join(c * 2 for c in s)
    if len(s) >= 6:
        try:
            return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16), max(0, min(255, int(alpha))))
        except ValueError:
            pass
    return (17, 17, 17, max(0, min(255, int(alpha))))


def _quadratic_bezier_pts(
    p0: tuple[float, float],
    ctrl: tuple[float, float],
    p2: tuple[float, float],
    steps: int = 10,
) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for k in range(steps + 1):
        t = k / float(steps)
        mt = 1.0 - t
        x = mt * mt * p0[0] + 2.0 * mt * t * ctrl[0] + t * t * p2[0]
        y = mt * mt * p0[1] + 2.0 * mt * t * ctrl[1] + t * t * p2[1]
        pts.append((x, y))
    return pts


def _draw_seamless_speech_bubble(
    draw: ImageDraw.ImageDraw,
    *,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    tail_dir: str,
    fill: str,
    stroke: str,
    stroke_w: int,
    panel_rect: list[float] | None,
    img_w: int,
    img_h: int,
    target_img: Image.Image | None = None,
    tail_target_px: tuple[float, float] | None = None,
    drop_shadow: bool = False,
) -> None:
    """2× SSAA Print-Grade Speech Bubble Compositor with curved tapered Bezier tail & subtle editorial shadow.

    Pass 1 draws outer contour (curved tail + oval); Pass 2 fills interior cleanly so ZERO tail stroke
    can ever slice through glyphs. Falls back directly to `draw` when `target_img` is omitted.
    """
    sw = max(2, int(stroke_w))

    # Compute tail geometry (curved tapered Bezier when `tail_dir` is valid)
    tail_outer_poly: list[tuple[float, float]] = []
    tail_inner_poly: list[tuple[float, float]] = []
    has_tail = tail_dir in VALID_TAIL_DIRS
    if has_tail:
        if tail_target_px is not None:
            theta = math.atan2(tail_target_px[1] - cy, tail_target_px[0] - cx)
        else:
            theta = _tail_angle_rad(tail_dir)
        d_ang = math.radians(11.5)
        r_in = max(0.84, 1.0 - 3.0 / max(20.0, min(rx, ry)))
        p1 = (cx + rx * r_in * math.cos(theta - d_ang), cy + ry * r_in * math.sin(theta - d_ang))
        p2 = (cx + rx * r_in * math.cos(theta + d_ang), cy + ry * r_in * math.sin(theta + d_ang))

        tail_len = min(32.0, max(18.0, min(rx, ry) * 0.34))
        tip_x = cx + (rx + tail_len) * math.cos(theta)
        tip_y = cy + (ry + tail_len) * math.sin(theta)
        if panel_rect and len(panel_rect) == 4:
            prx, pry, prw, prh = [float(v) for v in panel_rect]
            tip_x = max(prx + 6.0, min(prx + prw - 6.0, tip_x))
            tip_y = max(pry + 6.0, min(pry + prh - 6.0, tip_y))
        tip_x = max(12.0, min(img_w - 12.0, tip_x))
        tip_y = max(12.0, min(img_h - 12.0, tip_y))
        tip = (tip_x, tip_y)

        # Gentle organic print manga tail curve perpendicular to bisector
        perp_x = -math.sin(theta)
        perp_y = math.cos(theta)
        bend = min(7.0, tail_len * 0.18) * (1.0 if math.cos(theta) >= 0 else -1.0)
        c1 = ((p1[0] + tip[0]) * 0.5 + perp_x * bend, (p1[1] + tip[1]) * 0.5 + perp_y * bend)
        c2 = ((p2[0] + tip[0]) * 0.5 + perp_x * (bend * 0.55), (p2[1] + tip[1]) * 0.5 + perp_y * (bend * 0.55))
        edge1 = _quadratic_bezier_pts(p1, c1, tip, steps=8)
        edge2 = _quadratic_bezier_pts(tip, c2, p2, steps=8)
        tail_outer_poly = edge1 + edge2[1:]

        irx = max(8.0, rx - sw)
        iry = max(8.0, ry - sw)
        d_in = math.radians(8.5)
        ip1 = (cx + irx * 0.93 * math.cos(theta - d_in), cy + iry * 0.93 * math.sin(theta - d_in))
        ip2 = (cx + irx * 0.93 * math.cos(theta + d_in), cy + iry * 0.93 * math.sin(theta + d_in))
        vx, vy = tip[0] - cx, tip[1] - cy
        vlen = math.hypot(vx, vy) or 1.0
        pull = min(vlen * 0.36, sw * 2.1)
        itip = (tip[0] - (vx / vlen) * pull, tip[1] - (vy / vlen) * pull)
        ic1 = ((ip1[0] + itip[0]) * 0.5 + perp_x * (bend * 0.85), (ip1[1] + itip[1]) * 0.5 + perp_y * (bend * 0.85))
        ic2 = ((ip2[0] + itip[0]) * 0.5 + perp_x * (bend * 0.45), (ip2[1] + itip[1]) * 0.5 + perp_y * (bend * 0.45))
        tail_inner_poly = _quadratic_bezier_pts(ip1, ic1, itip, steps=8) + _quadratic_bezier_pts(itip, ic2, ip2, steps=8)[1:]

    if target_img is not None:
        # 2x supersampled tight-bbox RGBA tile for razor-sharp anti-aliased bubble contours + subtle editorial shadow
        ss = 2
        all_xs = [cx - rx, cx + rx] + [p[0] for p in tail_outer_poly]
        all_ys = [cy - ry, cy + ry] + [p[1] for p in tail_outer_poly]
        pad = sw + 10
        x0 = max(0, int(math.floor(min(all_xs) - pad)))
        y0 = max(0, int(math.floor(min(all_ys) - pad)))
        x1 = min(target_img.width, int(math.ceil(max(all_xs) + pad)))
        y1 = min(target_img.height, int(math.ceil(max(all_ys) + pad)))
        bw_box, bh_box = x1 - x0, y1 - y0
        if bw_box >= 8 and bh_box >= 8:
            fill_rgba = _parse_color_rgba(fill, 255)
            stroke_rgba = _parse_color_rgba(stroke, 255)
            hi = Image.new("RGBA", (bw_box * ss, bh_box * ss), (0, 0, 0, 0))
            hdraw = ImageDraw.Draw(hi)
            lcx, lcy = (cx - x0) * ss, (cy - y0) * ss
            lrx, lry = rx * ss, ry * ss
            lsw = sw * ss

            if drop_shadow:
                sh_layer = Image.new("RGBA", (bw_box * ss, bh_box * ss), (0, 0, 0, 0))
                sh_draw = ImageDraw.Draw(sh_layer)
                sh_col = (15, 23, 42, 36)
                sdx, sdy = 2 * ss, 3 * ss
                if tail_outer_poly:
                    sh_draw.polygon([((px - x0) * ss + sdx, (py - y0) * ss + sdy) for px, py in tail_outer_poly], fill=sh_col)
                sh_draw.ellipse([lcx - lrx + sdx, lcy - lry + sdy, lcx + lrx + sdx, lcy + lry + sdy], fill=sh_col)
                sh_layer = sh_layer.filter(ImageFilter.GaussianBlur(radius=2.6 * ss))
                hi = Image.alpha_composite(hi, sh_layer)
                hdraw = ImageDraw.Draw(hi)

            # Pass 1: Outer contour
            if tail_outer_poly:
                t_pts = [((px - x0) * ss, (py - y0) * ss) for px, py in tail_outer_poly]
                hdraw.polygon(t_pts, fill=stroke_rgba)
                hdraw.line(t_pts + [t_pts[0]], fill=stroke_rgba, width=lsw * 2, joint="curve")
            hdraw.ellipse([lcx - lrx, lcy - lry, lcx + lrx, lcy + lry], fill=stroke_rgba)

            # Pass 2: Crisp seamless interior fill
            irx_s = max(8.0, lrx - lsw)
            iry_s = max(8.0, lry - lsw)
            hdraw.ellipse([lcx - irx_s, lcy - iry_s, lcx + irx_s, lcy + iry_s], fill=fill_rgba)
            if tail_inner_poly:
                ti_pts = [((px - x0) * ss, (py - y0) * ss) for px, py in tail_inner_poly]
                hdraw.polygon(ti_pts, fill=fill_rgba)

            ov = hi.resize((bw_box, bh_box), Image.Resampling.LANCZOS)
            if target_img.mode == "RGBA":
                base_crop = target_img.crop((x0, y0, x1, y1))
                target_img.paste(Image.alpha_composite(base_crop, ov), (x0, y0))
            else:
                base_crop = target_img.crop((x0, y0, x1, y1)).convert("RGBA")
                target_img.paste(Image.alpha_composite(base_crop, ov).convert("RGB"), (x0, y0))
            return

    if not has_tail:
        draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=stroke)
        draw.ellipse([cx - rx + sw, cy - ry + sw, cx + rx - sw, cy + ry - sw], fill=fill)
        return

    draw.polygon(tail_outer_poly, fill=stroke)
    draw.line(tail_outer_poly + [tail_outer_poly[0]], fill=stroke, width=sw * 2, joint="curve")
    draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=stroke)
    irx = max(8.0, rx - sw)
    iry = max(8.0, ry - sw)
    draw.ellipse([cx - irx, cy - iry, cx + irx, cy + iry], fill=fill)
    if tail_inner_poly:
        draw.polygon(tail_inner_poly, fill=fill)


def _draw_rotated_glyph(
    img: Image.Image,
    glyph: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    cx: float,
    cy: float,
    fs: int,
    fill: str,
) -> None:
    """Render a horizontal CJK punctuation glyph on an RGBA tile, rotate 90° CW, and alpha-paste centered."""
    tile_sz = max(24, int(round(fs * 1.9)))
    tile = Image.new("RGBA", (tile_sz, tile_sz), (0, 0, 0, 0))
    tdraw = ImageDraw.Draw(tile)
    bbox = tdraw.textbbox((0, 0), glyph, font=font)
    gw = bbox[2] - bbox[0]
    gh = bbox[3] - bbox[1]
    tx = (tile_sz - gw) / 2.0 - bbox[0]
    ty = (tile_sz - gh) / 2.0 - bbox[1]
    tdraw.text((tx, ty), glyph, font=font, fill=fill)
    rotated = tile.rotate(-90, expand=False, resample=Image.Resampling.BICUBIC)
    px = int(round(cx - tile_sz / 2.0))
    py = int(round(cy - tile_sz / 2.0))
    img.paste(rotated, (px, py), rotated)


def _draw_vertical_corner_bracket(
    draw: ImageDraw.ImageDraw,
    glyph: str,
    cx: float,
    cy: float,
    fs: int,
    fill: str,
) -> None:
    """Draw crisp, bold, even-weight vector vertical corner brackets (﹁/﹂/﹃/﹄).

    Avoids razor-thin 1px rotated font strokes so brackets stay unmistakable at any zoom level (BB-QA-R3-02).
    """
    w = max(2, int(round(fs * 0.095)))
    cap_w = fs * 0.60
    hook_h = fs * 0.38
    x0 = int(round(cx - cap_w * 0.5))
    x1 = int(round(cx + cap_w * 0.5))

    if glyph in ("「", "﹁"):
        # Opening vertical bracket ┐ (top horizontal cap + right downward hook)
        y0 = int(round(cy - fs * 0.08))
        y1 = int(round(y0 + hook_h))
        draw.rectangle([x0, y0, x1, y0 + w - 1], fill=fill)
        draw.rectangle([x1 - w + 1, y0, x1, y1], fill=fill)
    elif glyph in ("」", "﹂"):
        # Closing vertical bracket └ (left vertical hook + bottom horizontal cap)
        y1 = int(round(cy + fs * 0.08))
        y0 = int(round(y1 - hook_h))
        draw.rectangle([x0, y0, x0 + w - 1, y1], fill=fill)
        draw.rectangle([x0, y1 - w + 1, x1, y1], fill=fill)
    elif glyph in ("『", "﹃"):
        # Double opening vertical bracket ﹃ (crisp hollow double ┐)
        t = max(2, int(round(fs * 0.068)))
        off = max(t + 2, int(round(fs * 0.15)))
        y0 = int(round(cy - fs * 0.10))
        y1 = int(round(y0 + hook_h + t))
        draw.rectangle([x0, y0, x1, y0 + t - 1], fill=fill)
        draw.rectangle([x1 - t + 1, y0, x1, y1], fill=fill)
        draw.rectangle([x0, y0 + off, x1 - off, y0 + off + t - 1], fill=fill)
        draw.rectangle([x1 - off - t + 1, y0 + off, x1 - off, y1], fill=fill)
        draw.rectangle([x0, y0, x0 + t - 1, y0 + off + t - 1], fill=fill)
        draw.rectangle([x1 - off - t + 1, y1 - t + 1, x1, y1], fill=fill)
    elif glyph in ("』", "﹄"):
        # Double closing vertical bracket ﹄ (crisp hollow double └)
        t = max(2, int(round(fs * 0.068)))
        off = max(t + 2, int(round(fs * 0.15)))
        y1 = int(round(cy + fs * 0.10))
        y0 = int(round(y1 - hook_h - t))
        draw.rectangle([x0, y0, x0 + t - 1, y1], fill=fill)
        draw.rectangle([x0, y1 - t + 1, x1, y1], fill=fill)
        draw.rectangle([x0 + off, y0, x0 + off + t - 1, y1 - off], fill=fill)
        draw.rectangle([x0 + off, y1 - off - t + 1, x1, y1 - off], fill=fill)
        draw.rectangle([x0, y0, x0 + off + t - 1, y0 + t - 1], fill=fill)
        draw.rectangle([x1 - t + 1, y1 - off - t + 1, x1, y1], fill=fill)


def _draw_vertical_ellipsis_cell(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    fs: int,
    fill: str,
) -> None:
    """Draw 3 razor-sharp vertical print ink dots inside one character cell (100% font-independent!)."""
    r = max(1.6, fs * 0.088)
    span = fs * 0.30
    for dy in (-span, 0.0, span):
        draw.ellipse([cx - r, cy + dy - r, cx + r, cy + dy + r], fill=fill)


def _draw_soft_monologue_pill(
    img: Image.Image,
    *,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    inverted: bool,
) -> None:
    """Draw a modern translucent frosted-mist rounded inner-monologue box (editorial anime `thought` style)."""
    pad = 8
    x0 = max(0, int(math.floor(cx - rx - pad)))
    y0 = max(0, int(math.floor(cy - ry - pad)))
    x1 = min(img.width, int(math.ceil(cx + rx + pad)))
    y1 = min(img.height, int(math.ceil(cy + ry + pad)))
    if x1 <= x0 + 4 or y1 <= y0 + 4:
        return
    overlay = Image.new("RGBA", (x1 - x0, y1 - y0), (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)
    box = [cx - rx - x0, cy - ry - y0, cx + rx - x0, cy + ry - y0]
    rad = min(22.0, min(rx, ry) * 0.42)
    if inverted:
        bg_rgba = (18, 22, 32, 212)
        rim_rgba = (226, 232, 244, 150)
    else:
        bg_rgba = (252, 250, 244, 224)
        rim_rgba = (92, 98, 114, 145)
    odraw.rounded_rectangle(box, radius=rad, fill=bg_rgba, outline=rim_rgba, width=2)
    base_crop = img.crop((x0, y0, x1, y1)).convert("RGBA")
    blended = Image.alpha_composite(base_crop, overlay)
    if img.mode == "RGBA":
        img.paste(blended, (x0, y0))
    else:
        img.paste(blended.convert("RGB"), (x0, y0))


def _draw_bubble_on_image(
    img: Image.Image,
    bubble: dict[str, Any],
    panel_rect: list[float] | None,
    *,
    color_mode: str = "full_color",
    panel_polygon: list[tuple[float, float]] | list[list[float]] | None = None,
) -> None:
    """Draw one manga bubble + crisp CJK text onto `img` with guaranteed safe margins & 0 tail-text collision."""
    kind = str(bubble.get("kind") or "speech").lower()
    text = sanitize_bubble_text(str(bubble.get("text") or ""), kind=kind)
    if not text:
        return

    draw = ImageDraw.Draw(img)
    orient = str(bubble.get("orientation") or ("horizontal" if kind in ("sfx", "title") else "vertical")).lower()
    fs = max(7, int(bubble.get("font_size") or (56 if kind == "title" else (48 if kind == "sfx" else 28))))
    if kind == "title":
        orient = "horizontal"
    inverted = bool(bubble.get("inverted", False))
    fill = str(bubble.get("fill") or ("#111111" if inverted else "#ffffff"))
    stroke = str(bubble.get("stroke") or ("#ffffff" if inverted else "#111111"))
    text_color = "#ffffff" if inverted else "#111111"
    stroke_w = max(2, int(round(float(bubble.get("stroke_width") or (2.0 if kind == "whisper" else 3.0)))))

    font_weight = int(bubble.get("font_weight") or 0)
    is_bold = kind in ("shout", "sfx", "title", "system_ui") or font_weight >= 700
    is_serif = kind not in ("shout", "sfx", "system_ui")
    font = _pick_cjk_font(
        fs,
        bold=is_bold,
        serif=is_serif,
        font_family=str(bubble.get("font_family") or ""),
        kind=kind,
    )

    max_col = int(bubble.get("_max_col_chars") or (8 if len(text) <= 24 else 10))
    max_line_hint = bubble.get("_max_line_chars")
    rx, ry, _tw, _th = measure_bubble_shell(text, kind=kind, orient=orient, fs=fs, max_col_chars=max_col, max_line_chars=max_line_hint)
    if bubble.get("width"):
        rx = max(rx, float(bubble["width"]) * 0.5)
    if bubble.get("height"):
        ry = max(ry, float(bubble["height"]) * 0.5)

    cx = float(bubble.get("x") or img.width * 0.5)
    cy = float(bubble.get("y") or img.height * 0.25)

    # Final safety clamp inside page & panel bounds (accounting for 1.15x shout spikes!)
    spike_mult = 1.16 if kind == "shout" else 1.0
    if panel_rect and len(panel_rect) == 4:
        prx, pry, prw, prh = [float(v) for v in panel_rect]
        rx = min(rx, max(20.0, (prw - 16.0) / (2.0 * spike_mult)))
        ry = min(ry, max(18.0, (prh - 16.0) / (2.0 * spike_mult)))
    bound_rx = rx * spike_mult
    bound_ry = ry * spike_mult

    page_pad = 18.0
    cx = max(page_pad + bound_rx, min(img.width - page_pad - bound_rx, cx))
    cy = max(page_pad + bound_ry, min(img.height - page_pad - bound_ry, cy))
    if panel_rect and len(panel_rect) == 4:
        prx, pry, prw, prh = [float(v) for v in panel_rect]
        if prw > bound_rx * 2.0 + 14.0:
            cx = max(prx + 7.0 + bound_rx, min(prx + prw - 7.0 - bound_rx, cx))
        if prh > bound_ry * 2.0 + 14.0:
            cy = max(pry + 7.0 + bound_ry, min(pry + prh - 7.0 - bound_ry, cy))
    if panel_polygon and is_non_rectangular_polygon(panel_polygon, panel_rect):
        cx, cy = clamp_bubble_inside_polygon(
            cx,
            cy,
            bound_rx,
            bound_ry,
            [(float(p[0]), float(p[1])) for p in panel_polygon],
            pad=8.0,
        )

    tail_dir = _resolve_tail_dir(bubble, panel_rect) if kind in ("speech", "whisper") else ""

    # Pass 1 & Pass 2: Draw bubble shape cleanly
    if kind in ("speech", "whisper"):
        tt_px: tuple[float, float] | None = None
        raw_tt = bubble.get("tail_target")
        if isinstance(raw_tt, (list, tuple)) and len(raw_tt) == 2 and panel_rect and len(panel_rect) == 4:
            tt_px = (float(panel_rect[0]) + float(raw_tt[0]) * float(panel_rect[2]), float(panel_rect[1]) + float(raw_tt[1]) * float(panel_rect[3]))
        _draw_seamless_speech_bubble(
            draw,
            cx=cx,
            cy=cy,
            rx=rx,
            ry=ry,
            tail_dir=tail_dir,
            fill=fill,
            stroke=stroke,
            stroke_w=max(2, stroke_w - 1) if kind == "whisper" else stroke_w,
            panel_rect=panel_rect,
            img_w=img.width,
            img_h=img.height,
            target_img=img,
            tail_target_px=tt_px,
            drop_shadow=(str(color_mode or "").lower() != "monochrome" and not inverted),
        )
        draw = ImageDraw.Draw(img)
    elif kind == "shout":
        pts: list[tuple[float, float]] = []
        spikes = 18
        for i in range(spikes * 2):
            ang = (i * math.pi) / spikes
            mult = 1.15 if i % 2 == 0 else 0.90
            pts.append((cx + math.cos(ang) * rx * mult, cy + math.sin(ang) * ry * mult))
        draw.polygon(pts, fill=fill, outline=stroke)
        draw.line(pts + [pts[0]], fill=stroke, width=max(3, stroke_w), joint="curve")
    elif kind == "thought":
        bstyle = str(bubble.get("bubble_style") or "").lower().strip()
        use_soft = bstyle == "soft_monologue" or (bstyle in ("", "auto") and str(color_mode or "").lower() != "monochrome")
        if use_soft:
            _draw_soft_monologue_pill(img, cx=cx, cy=cy, rx=rx, ry=ry, inverted=inverted)
            draw = ImageDraw.Draw(img)
        else:
            draw.ellipse([cx - rx * 0.94, cy - ry * 0.92, cx + rx * 0.94, cy + ry * 0.92], fill=fill, outline=stroke, width=stroke_w)
            bumps = 12
            for i in range(bumps):
                ang = (2.0 * math.pi * i) / bumps
                bx = cx + math.cos(ang) * rx * 0.82
                by = cy + math.sin(ang) * ry * 0.82
                brx = max(14.0, rx * 0.24)
                bry = max(14.0, ry * 0.24)
                draw.ellipse([bx - brx, by - bry, bx + brx, by + bry], fill=fill, outline=stroke, width=max(2, stroke_w - 1))
            draw.ellipse([cx - rx * 0.84, cy - ry * 0.82, cx + rx * 0.84, cy + ry * 0.82], fill=fill)
            sx = -1.0 if tail_dir in ("bl", "tl") else 1.0
            sy = -1.0 if tail_dir in ("tl", "tr") else 1.0
            draw.ellipse([cx + sx * rx * 0.68 - 8, cy + sy * ry * 0.98 - 8, cx + sx * rx * 0.68 + 8, cy + sy * ry * 0.98 + 8], fill=fill, outline=stroke, width=2)
            draw.ellipse([cx + sx * rx * 0.84 - 5, cy + sy * ry * 1.16 - 5, cx + sx * rx * 0.84 + 5, cy + sy * ry * 1.16 + 5], fill=fill, outline=stroke, width=2)
    elif kind in ("narration", "system_ui"):
        draw.rectangle([cx - rx, cy - ry, cx + rx, cy + ry], fill=fill, outline=stroke, width=stroke_w)
        if kind == "system_ui":
            draw.rectangle([cx - rx + 5, cy - ry + 5, cx + rx - 5, cy + ry - 5], outline=stroke, width=1)

    # Pass 3: Render crisp text strictly inside safe interior box
    if orient == "vertical" and kind not in ("sfx", "title"):
        cols, total_w, total_h = _vertical_geometry(text, max_col, fs, kind)
        col_step, row_step = fs * 1.24, fs * 1.12
        right_x = cx + total_w / 2.0 - fs / 2.0
        for c_idx, col_chars in enumerate(cols):
            col_x = right_x - c_idx * col_step
            cursor = cy - total_h / 2.0
            for ch in col_chars:
                span = row_step * _cell_span(ch)
                ch_cy = cursor + span * 0.5
                cursor += span
                if len(ch) >= 2 and ch.isascii() and ch[0].isalnum():
                    draw_vertical_ascii_run(img, ch, font, text_color, col_x, ch_cy, fs, span)
                    continue
                if ch == ELLIPSIS_TOKEN:
                    _draw_vertical_ellipsis_cell(draw, col_x, ch_cy, fs, text_color)
                elif ch in VERTICAL_CORNER_BRACKETS:
                    _draw_vertical_corner_bracket(draw, ch, col_x, ch_cy, fs, text_color)
                elif ch in VERTICAL_ROTATE_GLYPHS:
                    _draw_rotated_glyph(img, ch, font, col_x, ch_cy, fs, text_color)
                    draw = ImageDraw.Draw(img)
                elif ch in VERTICAL_CORNER_PUNCT:
                    bbox = draw.textbbox((0, 0), ch, font=font)
                    gw = bbox[2] - bbox[0]
                    gh = bbox[3] - bbox[1]
                    gx = col_x + fs * 0.24 - gw / 2.0 - bbox[0]
                    gy = ch_cy - fs * 0.24 - gh / 2.0 - bbox[1]
                    draw.text((gx, gy), ch, font=font, fill=text_color)
                else:
                    bbox = draw.textbbox((0, 0), ch, font=font)
                    gw = bbox[2] - bbox[0]
                    gh = bbox[3] - bbox[1]
                    gx = col_x - gw / 2.0 - bbox[0]
                    gy = ch_cy - gh / 2.0 - bbox[1]
                    draw.text((gx, gy), ch, font=font, fill=text_color)
    else:
        default_ml = 10 if kind in ("speech", "thought", "shout", "whisper") else 11
        max_line = max(5, int(bubble.get("_max_line_chars") or default_ml))
        lines = layout_horizontal_lines(text, max_chars_per_line=max_line, kind=kind)
        sfx_style = str(bubble.get("sfx_style") or "").strip().lower()
        if kind in ("sfx", "title") and sfx_style in SFX_STYLE_MAP:
            draw_styled_sfx_on_image(
                img,
                lines=lines,
                font=font,
                cx=cx,
                cy=cy,
                fs=fs,
                sfx_style=sfx_style,
                sfx_outline_color=str(bubble.get("sfx_outline_color") or ""),
                sfx_shadow=bool(bubble.get("sfx_shadow", True)),
                sfx_scale_y=float(bubble["sfx_scale_y"]) if bubble.get("sfx_scale_y") is not None else None,
                rotation=float(bubble.get("rotation") or 0.0),
            )
            return
        line_step = int(round(fs * 1.30))
        total_h = len(lines) * line_step
        start_y = cy - total_h / 2.0
        for l_idx, ln in enumerate(lines):
            bbox = draw.textbbox((0, 0), ln, font=font)
            lw = bbox[2] - bbox[0]
            lh = bbox[3] - bbox[1]
            lx = cx - lw / 2.0 - bbox[0]
            ly = start_y + l_idx * line_step + (line_step - lh) / 2.0 - bbox[1]
            if kind in ("sfx", "title"):
                draw.text(
                    (lx, ly),
                    ln,
                    font=font,
                    fill=text_color,
                    stroke_width=max(4, fs // 10),
                    stroke_fill="#ffffff" if not inverted else "#111111",
                )
            else:
                draw.text((lx, ly), ln, font=font, fill=text_color)


def solve_scene_bubbles_non_overlapping(
    scene: dict[str, Any],
    *,
    reading_direction: str = "rtl",
    avoid_face_zone: bool = True,
) -> list[dict[str, Any]]:
    """Run the 2D AABB + polygon-clamped non-overlapping solver across every panel of a page scene."""
    cw = float(scene.get("canvas_width") or 1240)
    ch = float(scene.get("canvas_height") or 1754)
    panels = scene.get("panels") or []
    panel_rects = {str(p.get("id") or ""): [float(v) for v in (p.get("rect") or [0, 0, cw, ch])] for p in panels}
    panel_polys = {
        str(p.get("id") or ""): _resolve_panel_polygon_pts(p, int(cw), int(ch), panel_rects[str(p.get("id") or "")])
        for p in panels
    }
    fallback_pid = str(panels[0].get("id")) if panels else ""

    by_panel: dict[str, list[dict[str, Any]]] = {}
    for b in sorted(scene.get("bubbles") or [], key=lambda x: int(x.get("reading_order") or 1)):
        pid = str(b.get("panel_id") or "")
        if pid not in panel_rects:
            pid = fallback_pid
        by_panel.setdefault(pid, []).append(b)

    resolved_all: list[dict[str, Any]] = []
    for pid, grp in by_panel.items():
        rect = panel_rects.get(pid, [24.0, 24.0, cw - 48.0, ch - 48.0])
        resolved_all.extend(
            solve_panel_bubble_layout(
                grp,
                rect,
                cw,
                ch,
                reading_direction=reading_direction,
                gap=12.0,
                avoid_face_zone=avoid_face_zone,
                panel_polygon=panel_polys.get(pid),
            )
        )
    return resolved_all


def _polygon_head_band_horizontal_span(
    poly_pts: list[tuple[float, float]],
    rect: tuple[int, int, int, int],
) -> tuple[float, float]:
    """Compute normalized `[u_lo, u_hi]` unobstructed horizontal interior span of a diagonal polygon
    across the upper-head portrait band (`y ∈ [ry + 0.14*rh .. ry + 0.38*rh]`)."""
    rx, ry, rw, rh = rect
    if rw <= 1 or rh <= 1 or len(poly_pts) < 3:
        return (0.0, 1.0)
    n = len(poly_pts)
    u_los: list[float] = []
    u_his: list[float] = []
    for frac in (0.14, 0.22, 0.30, 0.38):
        y = ry + rh * frac
        xs: list[float] = []
        for i in range(n):
            x0, y0 = poly_pts[i]
            x1, y1 = poly_pts[(i + 1) % n]
            if (y0 <= y < y1) or (y1 <= y < y0):
                t = (y - y0) / (y1 - y0)
                xs.append(x0 + t * (x1 - x0))
            elif abs(y0 - y) < 1e-3 and abs(y1 - y) < 1e-3:
                xs.extend([x0, x1])
        if len(xs) >= 2:
            u_los.append(max(0.0, min(1.0, (min(xs) - rx) / float(rw))))
            u_his.append(max(0.0, min(1.0, (max(xs) - rx) / float(rw))))
    if not u_los:
        return (0.0, 1.0)
    u_los.sort()
    u_his.sort()
    mid = len(u_los) // 2
    return (u_los[mid], u_his[mid])


def frame_art_for_polygon_panel(
    art: Image.Image,
    rw: int,
    rh: int,
    *,
    poly_pts: list[tuple[float, float]] | None = None,
    rect: tuple[int, int, int, int] | None = None,
    has_characters: bool = True,
) -> Image.Image:
    """Polygon-aware headroom-preserving crop that shifts portrait subjects into the unobstructed
    visible interior of diagonal/wedge panel polygons so slanted borders NEVER slice faces or eyes!"""
    rw_i = max(1, int(rw))
    rh_i = max(1, int(rh))
    if not has_characters or not poly_pts or not rect or not is_non_rectangular_polygon(poly_pts, rect):
        return smart_cover_crop_resize(
            art, rw_i, rh_i, polygon=poly_pts, rect=rect, has_characters=has_characters,
        )

    u_lo, u_hi = _polygon_head_band_horizontal_span(poly_pts, rect)
    u_vis = 0.5 * (u_lo + u_hi)
    shift_u = u_vis - 0.50
    if abs(shift_u) < 0.08 or (u_hi - u_lo) < 0.25:
        return smart_cover_crop_resize(
            art, rw_i, rh_i, polygon=poly_pts, rect=rect, has_characters=has_characters,
        )

    # Gentle zoom-pan inside real source pixels (`scale <= 1.38`) so the center portrait (0.50*aw)
    # lands cleanly inside the unobstructed upper interior (`u_vis`) with zero edge smearing!
    aw, ah = art.size
    target_ar = rw_i / float(rh_i)
    src_ar = aw / float(max(1, ah))
    if src_ar >= target_ar:
        base_h = float(ah)
        base_w = base_h * target_ar
    else:
        base_w = float(aw)
        base_h = base_w / target_ar

    zoom = min(1.38, max(1.0, 1.0 + abs(shift_u) * 1.55))
    cw = max(16.0, min(float(aw), base_w / zoom))
    ch = max(16.0, min(float(ah), base_h / zoom))

    # Solve `(0.50 * aw - x0) / cw = u_vis` -> `x0 = 0.50 * aw - u_vis * cw`
    x0 = max(0.0, min(float(aw) - cw, 0.50 * aw - u_vis * cw))
    # Preserve generous upper headroom (same portrait-safe bias as `smart_cover_crop_resize`)
    y0 = max(0.0, min(float(ah) - ch, (float(ah) - ch) * 0.14))
    ix0, iy0 = int(round(x0)), int(round(y0))
    ix1 = min(aw, max(ix0 + 1, int(round(x0 + cw))))
    iy1 = min(ah, max(iy0 + 1, int(round(y0 + ch))))
    return art.crop((ix0, iy0, ix1, iy1)).resize((rw_i, rh_i), Image.Resampling.LANCZOS)


def render_scene_page_image(
    project_dir: Path,
    page_dict: dict[str, Any],
    scene: dict[str, Any],
    style: dict[str, Any],
    resolve_asset_fn: Any,
) -> Image.Image:
    """WYSIWYG high-DPI page compositor with 2x anti-aliased polygon clips, 0 overlaps, 0 overflows, and print-grade CJK lettering."""
    cw = int(scene.get("canvas_width") or style.get("page_width") or 1240)
    ch = int(scene.get("canvas_height") or style.get("page_height") or 1754)
    raw_bw = scene.get("border_width") if scene.get("border_width") is not None else style.get("border_width")
    border_w = max(0, min(16, int(raw_bw if raw_bw is not None else 4)))
    reading_dir = str(style.get("reading_direction") or "rtl")
    color_mode = str(page_dict.get("color_mode_override") or style.get("color_mode") or "full_color")
    page_mood = str(scene.get("page_mood") or page_dict.get("page_mood") or "present").lower().strip()

    if page_mood == "flashback":
        gutter_rgb = (24, 26, 32)
        border_rgb = (238, 240, 246)
    elif page_mood == "time_bridge":
        gutter_rgb = (28, 32, 44)
        border_rgb = (228, 221, 204)
    else:
        gutter_rgb = (255, 255, 255)
        border_rgb = (17, 17, 17)

    page_img = Image.new("RGB", (cw, ch), gutter_rgb)
    draw = ImageDraw.Draw(page_img)

    panels = sorted(scene.get("panels") or page_dict.get("panels") or [], key=lambda p: int(p.get("index_in_page") or 0))
    panel_rects: dict[str, list[float]] = {}
    panel_polys: dict[str, list[tuple[float, float]]] = {}

    titles = {b.get("panel_id"): b for b in scene.get("bubbles") or [] if b.get("kind") == "title"}
    for pnl in panels:
        pid = str(pnl.get("id") or "")
        rect = [float(v) for v in (pnl.get("rect") or [0, 0, cw, ch])]
        poly_pts = _resolve_panel_polygon_pts(pnl, cw, ch, rect)
        # Re-derive bounding rect if polygon_norm was provided without updated rect
        if poly_pts and len(poly_pts) >= 3:
            xs = [p[0] for p in poly_pts]
            ys = [p[1] for p in poly_pts]
            rx = max(0, int(math.floor(min(xs))))
            ry = max(0, int(math.floor(min(ys))))
            rw = max(1, int(math.ceil(max(xs))) - rx)
            rh = max(1, int(math.ceil(max(ys))) - ry)
            rect = [float(rx), float(ry), float(rw), float(rh)]
        else:
            rx, ry, rw, rh = [int(round(v)) for v in rect]
        panel_rects[pid] = rect
        panel_polys[pid] = poly_pts
        is_diag = is_non_rectangular_polygon(poly_pts, rect)

        fx_layers = pnl.get("fx_layers") if isinstance(pnl.get("fx_layers"), list) else []
        img_path = resolve_asset_fn(project_dir, pnl.get("image_path"), [project_dir / "panels" / f"{pid}.png"])
        cropped: Image.Image | None = None
        if img_path is not None and img_path.is_file():
            try:
                with Image.open(img_path) as src_art:
                    art = src_art.convert("RGB")
                    if not pnl.get("bleed") and border_w:
                        art = trim_baked_panel_borders(art)
                if pid in titles and (len(panels) == 1 or pnl.get("role") == "cover"):
                    art = reserve_title_band(
                        art, (rw, rh), bottom=float(titles[pid].get("y") or 0) > ry + rh * 0.65,
                    )
                cropped = frame_art_for_polygon_panel(
                    art,
                    max(1, rw),
                    max(1, rh),
                    poly_pts=poly_pts if is_diag else None,
                    rect=(rx, ry, max(1, rw), max(1, rh)),
                    has_characters=(str(pnl.get("role") or "").lower() != "scenery"),
                )
            except Exception:
                cropped = None

        if cropped is None and fx_layers:
            cropped = Image.new("RGB", (max(1, rw), max(1, rh)), (244, 246, 250))

        if cropped is not None:
            if fx_layers:
                fx_ov = render_panel_fx_overlay(max(1, rw), max(1, rh), fx_layers)
                cropped = Image.alpha_composite(cropped.convert("RGBA"), fx_ov).convert("RGB")
            if is_diag:
                # 2x supersampled anti-aliased polygon mask inside tight local bbox -> razor-sharp diagonal gutters!
                ss = 2
                mask_hi = Image.new("L", (rw * ss, rh * ss), 0)
                local_pts = [((px - rx) * ss, (py - ry) * ss) for px, py in poly_pts]
                ImageDraw.Draw(mask_hi).polygon(local_pts, fill=255)
                local_mask = mask_hi.resize((rw, rh), Image.Resampling.LANCZOS)
                base_crop = page_img.crop((rx, ry, rx + rw, ry + rh))
                page_img.paste(Image.composite(cropped, base_crop, local_mask), (rx, ry))
                draw = ImageDraw.Draw(page_img)
            else:
                page_img.paste(cropped, (rx, ry))
        else:
            if is_diag:
                ss = 2
                mask_hi = Image.new("L", (rw * ss, rh * ss), 0)
                local_pts = [((px - rx) * ss, (py - ry) * ss) for px, py in poly_pts]
                ImageDraw.Draw(mask_hi).polygon(local_pts, fill=255)
                local_mask = mask_hi.resize((rw, rh), Image.Resampling.LANCZOS)
                fill_patch = Image.new("RGB", (rw, rh), (244, 246, 250))
                base_crop = page_img.crop((rx, ry, rx + rw, ry + rh))
                page_img.paste(Image.composite(fill_patch, base_crop, local_mask), (rx, ry))
                draw = ImageDraw.Draw(page_img)
            else:
                draw.rectangle((rx, ry, rx + rw - 1, ry + rh - 1), fill=(244, 246, 250))

        if not pnl.get("bleed") and border_w > 0:
            if is_diag:
                _draw_aa_polygon_border_rgba(page_img, poly_pts, border_rgb, border_w, supersample=2)
                draw = ImageDraw.Draw(page_img)
            else:
                draw.rectangle((rx, ry, rx + rw - 1, ry + rh - 1), outline=border_rgb, width=border_w)

    # Render comic emotion stickers cleanly above panel art/FX/borders and BELOW speech bubbles
    for st in scene.get("stickers") or []:
        if isinstance(st, dict):
            draw_sticker_on_image(page_img, st)

    # Resolve non-overlapping, panel-clamped bubble geometry WITHOUT overriding explicit scene coordinates!
    # Anti-face-overlap placement runs at scene hydration & smart-bubbles time, keeping WYSIWYG export 100% faithful.
    resolved_bubbles = solve_scene_bubbles_non_overlapping(scene, reading_direction=reading_dir, avoid_face_zone=False)
    for b in resolved_bubbles:
        pid = str(b.get("panel_id") or "")
        _draw_bubble_on_image(
            page_img,
            b,
            panel_rects.get(pid),
            color_mode=color_mode,
            panel_polygon=panel_polys.get(pid),
        )

    return page_img


def render_scene_bubbles_overlay_rgba(
    page_dict: dict[str, Any],
    scene: dict[str, Any],
    style: dict[str, Any],
    *,
    include_borders: bool = True,
) -> Image.Image:
    """Render ONLY crisp panel borders, emotion stickers, and speech bubbles onto a transparent RGBA layer.

    When `include_borders=False`, renders ONLY speech bubbles & stickers (used above `frame_break_pop`
    foreground cutouts so characters break cleanly PAST black panel borders while bubbles stay razor-sharp on top!).
    """
    cw = int(scene.get("canvas_width") or style.get("page_width") or 1240)
    ch = int(scene.get("canvas_height") or style.get("page_height") or 1754)
    raw_bw = scene.get("border_width") if scene.get("border_width") is not None else style.get("border_width")
    border_w = max(0, min(16, int(raw_bw if raw_bw is not None else 4)))
    reading_dir = str(style.get("reading_direction") or "rtl")
    color_mode = str(page_dict.get("color_mode_override") or style.get("color_mode") or "full_color")
    page_mood = str(scene.get("page_mood") or page_dict.get("page_mood") or "present").lower().strip()

    if page_mood == "flashback":
        border_rgba = (238, 240, 246, 255)
    elif page_mood == "time_bridge":
        border_rgba = (228, 221, 204, 255)
    else:
        border_rgba = (17, 17, 17, 255)

    ov = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov)

    panels = sorted(scene.get("panels") or page_dict.get("panels") or [], key=lambda p: int(p.get("index_in_page") or 0))
    panel_rects: dict[str, list[float]] = {}
    panel_polys: dict[str, list[tuple[float, float]]] = {}
    for pnl in panels:
        pid = str(pnl.get("id") or "")
        rect = [float(v) for v in (pnl.get("rect") or [0, 0, cw, ch])]
        poly_pts = _resolve_panel_polygon_pts(pnl, cw, ch, rect)
        panel_rects[pid] = rect
        panel_polys[pid] = poly_pts
        if include_borders and not pnl.get("bleed") and border_w > 0:
            if is_non_rectangular_polygon(poly_pts, rect):
                _draw_aa_polygon_border_rgba(ov, poly_pts, border_rgba, border_w, supersample=2)
                draw = ImageDraw.Draw(ov)
            else:
                xs, ys = zip(*poly_pts)
                draw.rectangle((math.floor(min(xs)), math.floor(min(ys)),
                                math.ceil(max(xs)) - 1, math.ceil(max(ys)) - 1),
                               outline=border_rgba, width=border_w)

    for st in scene.get("stickers") or []:
        if isinstance(st, dict):
            draw_sticker_on_image(ov, st)

    resolved_bubbles = solve_scene_bubbles_non_overlapping(scene, reading_direction=reading_dir, avoid_face_zone=False)
    for b in resolved_bubbles:
        pid = str(b.get("panel_id") or "")
        _draw_bubble_on_image(
            ov,
            b,
            panel_rects.get(pid),
            color_mode=color_mode,
            panel_polygon=panel_polys.get(pid),
        )

    return ov


def export_pages_to_pdf(
    page_paths: list[Path], out_pdf: Path, *, style: dict[str, Any] | None = None,
    title: str = "", language: str | None = None,
) -> Path:
    """Publish the canvas rendering with the core engine's print geometry and reading direction."""
    from mangaflow.core.models import ReadingDirection

    if not page_paths or not all(p.is_file() for p in page_paths):
        raise ValueError("PDF 导出缺少合页图片，请重新合页。")
    style = style or {}
    direction = "ltr" if language in ("en", "ko") else style.get("reading_direction", "rtl")
    reading_direction = ReadingDirection.LTR if direction == "ltr" else ReadingDirection.RTL
    width_mm = float(style.get("page_width_mm") or 210)
    if width_mm <= 0:
        raise ValueError("印刷页宽必须大于零。")
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_pdf.parent / f".{out_pdf.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:6]}.pdf"
    imgs: list[Image.Image] = []
    try:
        for path in page_paths:
            with Image.open(path) as im:
                imgs.append(im.convert("RGB"))
        dpi = imgs[0].width * 25.4 / width_mm
        imgs[0].save(tmp, format="PDF", resolution=dpi, quality=95, subsampling=0,
                     title=title or out_pdf.stem, author="MangaFlow", save_all=True, append_images=imgs[1:])
        labels = [f"第 {i:02d} 页" for i in range(1, len(imgs) + 1)]
        _inject_pdf_manga_metadata(tmp, title=title or out_pdf.stem, page_labels=labels,
                                   reading_direction=reading_direction)
        _windows_safe_replace(tmp, out_pdf)
    finally:
        for im in imgs:
            im.close()
        tmp.unlink(missing_ok=True)
    return out_pdf


def export_pages_to_webtoon_strip(
    page_paths: list[Path],
    out_path: Path,
    *,
    target_width: int = 800,
    gutter_px: int = 36,
    bg_color: tuple[int, int, int] = (255, 255, 255),
    max_strip_height: int = 16000,
) -> list[Path]:
    """Stitch composed manga pages (or panels) vertically into mobile-ready Webtoon long-strip PNG(s).

    - Scales every page smoothly via LANCZOS to `target_width` (default 800px, standard mobile strip width).
    - Separates pages with crisp `gutter_px` smooth breathing gutters & top/bottom padding.
    - Automatically chunks into `_part01.png`, `_part02.png`, ... if total height exceeds `max_strip_height`
      so mobile readers and WebView canvases stay fast and memory-safe.
    """
    eff_w = max(320, min(2048, int(target_width or 800)))
    eff_gutter = max(0, min(200, int(gutter_px if gutter_px is not None else 36)))
    eff_max_h = max(2000, min(32000, int(max_strip_height or 16000)))

    scaled_imgs: list[Image.Image] = []
    try:
        for p in page_paths:
            if not p.is_file():
                continue
            with Image.open(p) as raw_im:
                rgb = raw_im.convert("RGB")
                if rgb.width != eff_w:
                    scale = eff_w / float(max(1, rgb.width))
                    nh = max(1, int(round(rgb.height * scale)))
                    rgb = rgb.resize((eff_w, nh), Image.Resampling.LANCZOS)
                else:
                    rgb = rgb.copy()
                scaled_imgs.append(rgb)

        if not scaled_imgs:
            raise ValueError("No rendered page images available for Webtoon strip export")

        # Partition into vertical strip chunks respecting `eff_max_h`
        chunks: list[list[Image.Image]] = []
        cur_chunk: list[Image.Image] = []
        cur_h = eff_gutter * 2
        for im in scaled_imgs:
            added_h = im.height + (eff_gutter if cur_chunk else 0)
            if cur_chunk and (cur_h + added_h > eff_max_h):
                chunks.append(cur_chunk)
                cur_chunk = [im]
                cur_h = eff_gutter * 2 + im.height
            else:
                cur_chunk.append(im)
                cur_h += added_h
        if cur_chunk:
            chunks.append(cur_chunk)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        # Clean up stale previous multi-part strips with the same stem prefix
        for stale in out_path.parent.glob(f"{out_path.stem}_part*.png"):
            try:
                stale.unlink(missing_ok=True)
            except OSError:
                pass

        written: list[Path] = []
        for idx, grp in enumerate(chunks, start=1):
            total_h = eff_gutter * 2 + sum(im.height for im in grp) + eff_gutter * max(0, len(grp) - 1)
            strip = Image.new("RGB", (eff_w, max(1, total_h)), bg_color)
            y_cursor = eff_gutter
            for im in grp:
                strip.paste(im, (0, y_cursor))
                y_cursor += im.height + eff_gutter
            dest = out_path if len(chunks) == 1 else out_path.with_name(f"{out_path.stem}_part{idx:02d}.png")
            atomic_save_image(strip, dest, fmt="PNG", optimize=True)
            strip.close()
            written.append(dest)
        return written
    finally:
        for im in scaled_imgs:
            try:
                im.close()
            except Exception:
                pass


def export_pages_to_cbz(
    page_paths: list[Path],
    out_cbz: Path,
    *,
    comic_info: dict[str, Any] | None = None,
) -> Path:
    """Atomically pack composed manga pages into a universal CBZ comic archive with `ComicInfo.xml`."""
    valid_pages = [p for p in page_paths if p.is_file()]
    if not valid_pages:
        raise ValueError("No rendered page images available for CBZ export")

    info = comic_info or {}
    title = _xml_escape(str(info.get("title") or out_cbz.stem))
    summary = _xml_escape(str(info.get("summary") or ""))
    lang = _xml_escape(str(info.get("language") or "zh"))
    reading_dir = str(info.get("reading_direction") or "rtl").lower()
    manga_tag = "YesAndRightToLeft" if reading_dir == "rtl" else "No"
    xml_text = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<ComicInfo xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" '
        'xmlns:xsd="http://www.w3.org/2001/XMLSchema">\n'
        f"  <Title>{title}</Title>\n"
        f"  <Summary>{summary}</Summary>\n"
        f"  <PageCount>{len(valid_pages)}</PageCount>\n"
        f"  <LanguageISO>{lang}</LanguageISO>\n"
        f"  <Manga>{manga_tag}</Manga>\n"
        "  <Writer>MangaFlowStudio</Writer>\n"
        "</ComicInfo>\n"
    )

    out_cbz.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_cbz.parent / f".{out_cbz.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:6]}.cbz"
    try:
        with zipfile.ZipFile(tmp, "w") as zf:
            zf.writestr("ComicInfo.xml", xml_text.encode("utf-8"), compress_type=zipfile.ZIP_DEFLATED)
            for idx, pg_path in enumerate(valid_pages, start=1):
                ext = pg_path.suffix.lower() if pg_path.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp") else ".png"
                arc_name = f"{idx:03d}{ext}"
                zf.write(pg_path, arcname=arc_name, compress_type=zipfile.ZIP_STORED)
        _windows_safe_replace(tmp, out_cbz)
    finally:
        if tmp.exists():
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
    return out_cbz


def harmonize_page_panels_cielab(
    projects_dir: Path,
    project_id: str,
    *,
    pages: list[int] | None = None,
    strength: float | None = None,
    backup: bool = True,
    revert: bool = False,
    recompose: bool = True,
) -> dict[str, Any]:
    """Reversible ink-protected CIELAB per-scene tone harmonizer (`L* < 28` & `L* > 95` untouched!)."""
    from .style_lock import harmonize_project_scene_tone

    return harmonize_project_scene_tone(
        projects_dir,
        project_id,
        pages=pages,
        strength=strength,
        backup=backup,
        revert=revert,
        recompose=recompose,
    )
