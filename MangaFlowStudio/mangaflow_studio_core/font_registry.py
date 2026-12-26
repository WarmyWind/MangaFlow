"""Commercial-grade CJK Manga Font Registry for MangaFlowStudio.

Discovers and serves:
  1) Bundled open-source commercial fonts (SIL OFL 1.1) in `MangaFlowStudio/assets/fonts/`
  2) User-installed custom fonts in `~/.mangaflow/fonts/` (overridable via `USER_FONTS_DIR`)
  3) Verified CJK system fonts installed on Windows (`C:\\Windows\\Fonts\\`)

Provides safe font-ID lookup (strict whitelist, zero path traversal) for WebView2/Browser
`@font-face` streaming AND intelligent matching for Pillow WYSIWYG PNG/PDF lettering export.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

from . import STUDIO_ROOT

ALLOWED_FONT_EXTS: frozenset[str] = frozenset({".ttf", ".otf", ".ttc"})

MIME_BY_EXT: dict[str, str] = {
    ".ttf": "font/ttf",
    ".otf": "font/otf",
    ".ttc": "font/collection",
}

FORMAT_BY_EXT: dict[str, str] = {
    ".ttf": "truetype",
    ".otf": "opentype",
    ".ttc": "collection",
}

BUNDLED_FONTS_DIR: Path = (STUDIO_ROOT / "assets" / "fonts").resolve()
SYSTEM_FONTS_DIR: Path = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"


def _resolve_default_user_fonts_dir() -> Path:
    try:
        return Path.home() / ".mangaflow" / "fonts"
    except Exception:
        return STUDIO_ROOT / ".mangaflow" / "fonts"


USER_FONTS_DIR: Path = _resolve_default_user_fonts_dir()

_VALID_FONT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,80}$")

# Curated bundled open-source commercial fonts (ordered by priority)
_BUNDLED_SPECS: list[dict[str, Any]] = [
    {
        "filename": "ChillRoundM.ttf",
        "id": "chill_round",
        "name": "寒蝉半圆体",
        "description": "日漫常规对白气泡首选，圆润饱满易读（SIL OFL 可商用）",
        "category": "dialogue",
        "css_family": "MF_ChillRound",
        "fallback_stack": '"MF_ChillRound", "Noto Sans SC", "Microsoft YaHei", sans-serif',
        "recommended_for": ["speech", "thought", "whisper"],
        "aliases": ["chillround", "chillroundm", "chill_round", "寒蝉半圆体", "寒蝉", "圆体", "youyuan", "幼圆"],
        "weight": 500,
        "is_variable": False,
    },
    {
        "filename": "LXGWWenKai-Medium.ttf",
        "id": "lxgw_wenkai",
        "name": "霞鹜文楷 Medium",
        "description": "温暖手写感文艺正楷，适合旁白、回忆与抒情对白（SIL OFL 可商用）",
        "category": "narration",
        "css_family": "MF_LXGWWenKai",
        "fallback_stack": '"MF_LXGWWenKai", "KaiTi", "Noto Serif SC", serif',
        "recommended_for": ["narration", "thought", "speech"],
        "aliases": ["lxgwwenkai", "lxgw_wenkai", "lxgw wenkai", "wenkai", "霞鹜文楷", "文楷"],
        "weight": 500,
        "is_variable": False,
    },
    {
        "filename": "SmileySans-Oblique.ttf",
        "id": "smiley_sans",
        "name": "得意黑",
        "description": "现代漫画呐喊、标题与拟声词利器，极富动感张力（SIL OFL 可商用）",
        "category": "sfx",
        "css_family": "MF_SmileySans",
        "fallback_stack": '"MF_SmileySans", "Noto Sans SC", "SimHei", sans-serif',
        "recommended_for": ["shout", "sfx", "title"],
        "aliases": ["smileysans", "smiley_sans", "smiley sans", "得意黑"],
        "weight": 700,
        "is_variable": False,
    },
]

# Curated Windows CJK system fonts (only registered when the font file genuinely exists on disk)
_WINDOWS_SYSTEM_SPECS: list[dict[str, Any]] = [
    {
        "filename": "NotoSansSC-VF.ttf",
        "id": "noto_sans_sc",
        "name": "思源黑体 (Noto Sans SC)",
        "description": "现代清晰无衬线黑体，适合呐喊、系统提示与现代感对白",
        "category": "sfx",
        "css_family": "MF_NotoSansSC",
        "fallback_stack": '"MF_NotoSansSC", "Noto Sans SC", "Microsoft YaHei", sans-serif',
        "local_names": ["Noto Sans SC"],
        "recommended_for": ["shout", "system_ui", "sfx", "speech"],
        "aliases": ["noto sans sc", "notosanssc", "source han sans", "思源黑体", "pingfang sc", "pingfang"],
        "weight": 500,
        "is_variable": True,
    },
    {
        "filename": "NotoSerifSC-VF.ttf",
        "id": "noto_serif_sc",
        "name": "思源宋体 (Noto Serif SC)",
        "description": "经典日漫出版级明朝体，适合正式对白与文学旁白",
        "category": "dialogue",
        "css_family": "MF_NotoSerifSC",
        "fallback_stack": '"MF_NotoSerifSC", "Noto Serif SC", "SimSun", serif',
        "local_names": ["Noto Serif SC"],
        "recommended_for": ["speech", "narration", "thought"],
        "aliases": ["noto serif sc", "notoserifsc", "source han serif", "songti sc", "stsong", "思源宋体"],
        "weight": 500,
        "is_variable": True,
    },
    {
        "filename": "UDDigiKyokashoN-B.ttc",
        "id": "ud_kyokasho_b",
        "name": "UD 教科书体（粗）",
        "description": "日本通用设计教科书粗体，日漫强调对白与标题质感出众",
        "category": "dialogue",
        "css_family": "MF_UDKyokashoB",
        "fallback_stack": '"MF_UDKyokashoB", "UD Digi Kyokasho N-B", "UD Digi Kyokasho N", serif',
        "local_names": ["UD Digi Kyokasho N-B", "UD Digi Kyokasho N Bold", "UD Digi Kyokasho N"],
        "recommended_for": ["speech", "shout", "title"],
        "aliases": ["ud digi kyokasho n-b", "uddigikyokashon-b", "ud教科书体粗", "教科书体粗"],
        "weight": 700,
        "is_variable": False,
    },
    {
        "filename": "UDDigiKyokashoN-R.ttc",
        "id": "ud_kyokasho_r",
        "name": "UD 教科书体（常规）",
        "description": "日本通用设计教科书常规体，笔画温柔易读，适合日常/校园漫",
        "category": "narration",
        "css_family": "MF_UDKyokashoR",
        "fallback_stack": '"MF_UDKyokashoR", "UD Digi Kyokasho N-R", "UD Digi Kyokasho N", serif',
        "local_names": ["UD Digi Kyokasho N-R", "UD Digi Kyokasho N"],
        "recommended_for": ["narration", "speech", "thought"],
        "aliases": ["ud digi kyokasho n-r", "ud digi kyokasho n", "uddigikyokashon-r", "ud教科书体", "教科书体"],
        "weight": 400,
        "is_variable": False,
    },
    {
        "filename": "simkai.ttf",
        "id": "simkai",
        "name": "楷体 (KaiTi)",
        "description": "传统手写楷书风格，适合内心独白、回忆与古风旁白",
        "category": "narration",
        "css_family": "MF_SimKai",
        "fallback_stack": '"MF_SimKai", "KaiTi", "STKaiti", serif',
        "local_names": ["KaiTi", "楷体"],
        "recommended_for": ["narration", "thought"],
        "aliases": ["kaiti", "stkaiti", "simkai", "楷体"],
        "weight": 400,
        "is_variable": False,
    },
    {
        "filename": "simhei.ttf",
        "id": "simhei",
        "name": "黑体 (SimHei)",
        "description": "方正厚重经典黑体，适合呐喊、冲击台词与粗体拟声词",
        "category": "sfx",
        "css_family": "MF_SimHei",
        "fallback_stack": '"MF_SimHei", "SimHei", sans-serif',
        "local_names": ["SimHei", "黑体"],
        "recommended_for": ["shout", "sfx", "title"],
        "aliases": ["simhei", "heiti sc", "黑体"],
        "weight": 600,
        "is_variable": False,
    },
    {
        "filename": "msyh.ttc",
        "id": "msyh",
        "name": "微软雅黑",
        "description": "高辨识度现代屏幕字体，适合系统 UI 框与简洁对白",
        "category": "general",
        "css_family": "MF_MSYH",
        "fallback_stack": '"MF_MSYH", "Microsoft YaHei", sans-serif',
        "local_names": ["Microsoft YaHei", "微软雅黑"],
        "recommended_for": ["system_ui", "speech"],
        "aliases": ["microsoft yahei", "微软雅黑", "msyh"],
        "weight": 400,
        "is_variable": False,
    },
    {
        "filename": "msyhbd.ttc",
        "id": "msyhbd",
        "name": "微软雅黑（粗体）",
        "description": "加粗微软雅黑，适合强情绪对白与醒目提示框",
        "category": "sfx",
        "css_family": "MF_MSYHBold",
        "fallback_stack": '"MF_MSYHBold", "Microsoft YaHei", sans-serif',
        "local_names": ["Microsoft YaHei Bold", "Microsoft YaHei"],
        "recommended_for": ["shout", "system_ui", "title"],
        "aliases": ["microsoft yahei bold", "msyhbd", "微软雅黑粗体"],
        "weight": 700,
        "is_variable": False,
    },
    {
        "filename": "simfang.ttf",
        "id": "simfang",
        "name": "仿宋 (FangSong)",
        "description": "清秀纤长仿宋体，适合信件、文献摘录与低语旁白",
        "category": "narration",
        "css_family": "MF_SimFang",
        "fallback_stack": '"MF_SimFang", "FangSong", serif',
        "local_names": ["FangSong", "仿宋"],
        "recommended_for": ["narration", "whisper"],
        "aliases": ["fangsong", "stfangsong", "simfang", "仿宋"],
        "weight": 400,
        "is_variable": False,
    },
    {
        "filename": "Deng.ttf",
        "id": "deng",
        "name": "等线 (DengXian)",
        "description": "轻量现代等线体，适合科技界面、轻声低语与清爽对白",
        "category": "general",
        "css_family": "MF_DengXian",
        "fallback_stack": '"MF_DengXian", "DengXian", sans-serif',
        "local_names": ["DengXian", "等线"],
        "recommended_for": ["whisper", "system_ui", "speech"],
        "aliases": ["dengxian", "deng", "等线"],
        "weight": 400,
        "is_variable": False,
    },
    {
        "filename": "YuGothM.ttc",
        "id": "yugoth_m",
        "name": "游黑体 (Yu Gothic)",
        "description": "日本游黑体，现代日漫少年/青年连载感十足",
        "category": "general",
        "css_family": "MF_YuGothic",
        "fallback_stack": '"MF_YuGothic", "Yu Gothic Medium", "Yu Gothic", sans-serif',
        "local_names": ["Yu Gothic Medium", "Yu Gothic"],
        "recommended_for": ["speech", "shout", "system_ui"],
        "aliases": ["yu gothic", "yu gothic medium", "yugoth", "yugothm", "游黑体"],
        "weight": 500,
        "is_variable": False,
    },
    {
        "filename": "yumin.ttf",
        "id": "yumin",
        "name": "游明朝 (Yu Mincho)",
        "description": "正统日本漫画出版级游明朝体，情感层次细腻",
        "category": "dialogue",
        "css_family": "MF_YuMincho",
        "fallback_stack": '"MF_YuMincho", "Yu Mincho", serif',
        "local_names": ["Yu Mincho"],
        "recommended_for": ["speech", "narration", "thought"],
        "aliases": ["yu mincho", "yumin", "yumincho", "游明朝"],
        "weight": 400,
        "is_variable": False,
    },
    {
        "filename": "simsun.ttc",
        "id": "simsun",
        "name": "传统宋体 (SimSun)",
        "description": "经典印刷宋体，锐利清晰的传统连载漫画风格",
        "category": "general",
        "css_family": "MF_SimSun",
        "fallback_stack": '"MF_SimSun", "SimSun", serif',
        "local_names": ["SimSun", "宋体"],
        "recommended_for": ["narration", "speech"],
        "aliases": ["simsun", "songti", "宋体"],
        "weight": 400,
        "is_variable": False,
    },
]

_GENERIC_CSS_KEYWORDS: frozenset[str] = frozenset({
    "serif",
    "sans-serif",
    "monospace",
    "cursive",
    "fantasy",
    "system-ui",
    "ui-sans-serif",
    "ui-serif",
    "-apple-system",
})


def _norm_key(s: str) -> str:
    return re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", str(s or "").strip().lower())


def _slugify_font_id(stem: str, prefix: str = "") -> str:
    clean = re.sub(r"[^A-Za-z0-9]+", "_", stem).strip("_").lower()
    if not clean:
        clean = "custom_font"
    full = f"{prefix}{clean}" if prefix else clean
    return full[:64]


def _pascal_css_family(stem: str, prefix: str = "MF_") -> str:
    parts = [p for p in re.split(r"[^A-Za-z0-9]+", stem) if p]
    body = "".join(p[:1].upper() + p[1:] for p in parts) or "CustomFont"
    return f"{prefix}{body}"[:48]


def _make_entry(
    *,
    font_id: str,
    name: str,
    description: str,
    category: str,
    css_family: str,
    fallback_stack: str,
    file_path: Path,
    bundled: bool,
    source: str,
    recommended_for: list[str],
    local_names: list[str] | None = None,
    aliases: list[str] | None = None,
    weight: int = 400,
    is_variable: bool = False,
) -> dict[str, Any]:
    ext = file_path.suffix.lower()
    return {
        "id": font_id,
        "name": name,
        "description": description,
        "category": category,
        "css_family": css_family,
        "fallback_stack": fallback_stack,
        "file_path": str(file_path.resolve()),
        "file_url": f"/api/workbench/fonts/{font_id}/file",
        "mime_type": MIME_BY_EXT.get(ext, "application/octet-stream"),
        "format": FORMAT_BY_EXT.get(ext, "truetype"),
        "local_names": list(local_names or []),
        "bundled": bool(bundled),
        "source": source,
        "recommended_for": list(recommended_for),
        "weight": int(weight),
        "is_variable": bool(is_variable),
        "_aliases": list(aliases or []),
    }


def _discover_fonts_internal() -> list[dict[str, Any]]:
    """Scan bundled, user custom, and verified Windows system fonts in recommendation order."""
    entries: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    seen_bundled_files: set[str] = set()

    def _unique_id(base_id: str) -> str:
        cand = base_id
        idx = 2
        while cand in used_ids:
            cand = f"{base_id}_{idx}"
            idx += 1
        used_ids.add(cand)
        return cand

    # 1. Bundled open-source commercial fonts (`assets/fonts/`)
    bundled_dir = Path(BUNDLED_FONTS_DIR)
    if bundled_dir.is_dir():
        # Curated priority fonts first
        for spec in _BUNDLED_SPECS:
            fpath = bundled_dir / spec["filename"]
            if fpath.is_file() and fpath.suffix.lower() in ALLOWED_FONT_EXTS:
                fid = _unique_id(spec["id"])
                seen_bundled_files.add(fpath.name.lower())
                entries.append(
                    _make_entry(
                        font_id=fid,
                        name=spec["name"],
                        description=spec["description"],
                        category=spec["category"],
                        css_family=spec["css_family"],
                        fallback_stack=spec["fallback_stack"],
                        file_path=fpath,
                        bundled=True,
                        source="bundled",
                        recommended_for=spec["recommended_for"],
                        aliases=spec.get("aliases"),
                        weight=spec.get("weight", 400),
                        is_variable=spec.get("is_variable", False),
                    )
                )
        # Any additional font files dropped in `assets/fonts/`
        for fpath in sorted(bundled_dir.iterdir(), key=lambda p: p.name.lower()):
            if not fpath.is_file() or fpath.suffix.lower() not in ALLOWED_FONT_EXTS:
                continue
            if fpath.name.lower() in seen_bundled_files:
                continue
            fid = _unique_id(_slugify_font_id(fpath.stem))
            css_fam = _pascal_css_family(fpath.stem, "MF_")
            entries.append(
                _make_entry(
                    font_id=fid,
                    name=fpath.stem,
                    description="内置漫画字体资源",
                    category="general",
                    css_family=css_fam,
                    fallback_stack=f'"{css_fam}", "Noto Sans SC", sans-serif',
                    file_path=fpath,
                    bundled=True,
                    source="bundled",
                    recommended_for=["speech", "narration"],
                    aliases=[fpath.stem, fpath.name],
                )
            )

    # 2. User custom fonts (`USER_FONTS_DIR`, default `~/.mangaflow/fonts/`)
    user_dir = Path(USER_FONTS_DIR)
    if user_dir.is_dir():
        for fpath in sorted(user_dir.iterdir(), key=lambda p: p.name.lower()):
            if not fpath.is_file() or fpath.suffix.lower() not in ALLOWED_FONT_EXTS:
                continue
            fid = _unique_id(_slugify_font_id(fpath.stem, prefix="user_"))
            css_fam = _pascal_css_family(fpath.stem, "MF_User_")
            entries.append(
                _make_entry(
                    font_id=fid,
                    name=f"{fpath.stem}（自定义）",
                    description="用户自定义导入字体（~/.mangaflow/fonts/）",
                    category="general",
                    css_family=css_fam,
                    fallback_stack=f'"{css_fam}", "Noto Sans SC", sans-serif',
                    file_path=fpath,
                    bundled=False,
                    source="user",
                    recommended_for=["speech", "narration", "sfx"],
                    aliases=[fpath.stem, fpath.name, fid],
                )
            )

    # 3. Verified Windows CJK system fonts
    sys_dir = Path(SYSTEM_FONTS_DIR)
    if sys_dir.is_dir():
        for spec in _WINDOWS_SYSTEM_SPECS:
            fpath = sys_dir / spec["filename"]
            if not fpath.is_file() or fpath.suffix.lower() not in ALLOWED_FONT_EXTS:
                continue
            fid = _unique_id(spec["id"])
            entries.append(
                _make_entry(
                    font_id=fid,
                    name=spec["name"],
                    description=spec["description"],
                    category=spec["category"],
                    css_family=spec["css_family"],
                    fallback_stack=spec["fallback_stack"],
                    file_path=fpath,
                    bundled=False,
                    source="system",
                    recommended_for=spec["recommended_for"],
                    local_names=spec.get("local_names"),
                    aliases=spec.get("aliases"),
                    weight=spec.get("weight", 400),
                    is_variable=spec.get("is_variable", False),
                )
            )

    return entries


def list_fonts(*, include_file_path: bool = False) -> list[dict[str, Any]]:
    """Return available manga lettering fonts ordered by recommendation.

    By default (`include_file_path=False`), internal OS absolute `file_path` is stripped for API safety.
    """
    out: list[dict[str, Any]] = []
    for item in _discover_fonts_internal():
        public = {k: v for k, v in item.items() if not k.startswith("_")}
        if not include_file_path:
            public.pop("file_path", None)
        out.append(public)
    return out


def get_public_fonts_catalog() -> list[dict[str, Any]]:
    """Return API-safe font metadata list (no OS file paths)."""
    return list_fonts(include_file_path=False)


def get_font_file_path(font_id: str) -> Path:
    """Strictly look up a whitelisted font file path by `font_id` (prevents path traversal)."""
    fid = str(font_id or "").strip()
    if not fid or not _VALID_FONT_ID_RE.match(fid) or "/" in fid or "\\" in fid or ".." in fid:
        raise ValueError(f"Invalid font_id: {font_id!r}")

    allowed_roots = [
        Path(BUNDLED_FONTS_DIR).resolve(),
        Path(USER_FONTS_DIR).resolve(),
        Path(SYSTEM_FONTS_DIR).resolve(),
    ]
    for item in _discover_fonts_internal():
        if item["id"] == fid:
            fpath = Path(item["file_path"]).resolve()
            if (
                fpath.is_file()
                and fpath.suffix.lower() in ALLOWED_FONT_EXTS
                and any(fpath.is_relative_to(root) for root in allowed_roots)
            ):
                return fpath
            raise FileNotFoundError(f"Font file missing for '{fid}'")
    raise FileNotFoundError(f"Font '{fid}' not found")


def get_font_mime_type(path: Path) -> str:
    return MIME_BY_EXT.get(path.suffix.lower(), "application/octet-stream")


def _split_css_tokens(font_spec: str) -> list[str]:
    if not font_spec:
        return []
    tokens: list[str] = []
    for raw in str(font_spec).split(","):
        tok = raw.strip().strip('"').strip("'").strip()
        if tok:
            tokens.append(tok)
    return tokens


def _match_entry_by_token(token: str, entries: list[dict[str, Any]], *, bold: bool = False) -> dict[str, Any] | None:
    tok_low = token.strip().lower()
    if not tok_low or tok_low in _GENERIC_CSS_KEYWORDS:
        return None
    tok_norm = _norm_key(token)
    by_id = {e["id"].lower(): e for e in entries}

    # 1. Exact id / css_family / filename / stem match
    if tok_low in by_id:
        return by_id[tok_low]
    for e in entries:
        fp = Path(e["file_path"])
        if tok_low in (
            e["css_family"].lower(),
            fp.name.lower(),
            fp.stem.lower(),
            e["name"].lower(),
        ):
            return e

    # 2. Exact match against local_names / curated aliases
    for e in entries:
        alias_pool = [a.lower() for a in e.get("_aliases", [])] + [ln.lower() for ln in e.get("local_names", [])]
        if tok_low in alias_pool:
            # Handle bold preference for Microsoft YaHei / UD Kyokasho when generic base name is passed
            if bold and e["id"] == "msyh" and "msyhbd" in by_id:
                return by_id["msyhbd"]
            if bold and e["id"] == "ud_kyokasho_r" and "ud_kyokasho_b" in by_id:
                return by_id["ud_kyokasho_b"]
            return e

    # 3. Normalized alphanumeric/CJK exact match (e.g. "ChillRound" -> "chill_round", "NotoSerifSC" -> "noto_serif_sc")
    if tok_norm:
        for e in entries:
            fp = Path(e["file_path"])
            norms = {
                _norm_key(e["id"]),
                _norm_key(e["css_family"]),
                _norm_key(fp.stem),
                _norm_key(e["name"]),
                *(_norm_key(a) for a in e.get("_aliases", [])),
                *(_norm_key(ln) for ln in e.get("local_names", [])),
            }
            if tok_norm in norms:
                if bold and e["id"] == "msyh" and "msyhbd" in by_id:
                    return by_id["msyhbd"]
                if bold and e["id"] == "ud_kyokasho_r" and "ud_kyokasho_b" in by_id:
                    return by_id["ud_kyokasho_b"]
                return e

    # 4. Safe substring match for partial names like "ChillRound", "LXGW", "SmileySans", "WenKai"
    if len(tok_norm) >= 4:
        for e in entries:
            fp = Path(e["file_path"])
            hay = " ".join([
                _norm_key(e["id"]),
                _norm_key(e["css_family"]),
                _norm_key(fp.stem),
                _norm_key(e["name"]),
            ])
            if tok_norm in hay:
                return e

    return None


def resolve_font_entry(
    font_spec: str,
    *,
    bold: bool = False,
    serif: bool = True,
    kind: str = "speech",
    fallback_to_default: bool = True,
) -> dict[str, Any] | None:
    """Resolve a font ID, CSS family, filename, or legacy CSS stack to a registered font entry."""
    entries = _discover_fonts_internal()
    if not entries:
        return None

    tokens = _split_css_tokens(font_spec)
    for tok in tokens:
        matched = _match_entry_by_token(tok, entries, bold=bold)
        if matched is not None:
            return matched

    if not fallback_to_default:
        return None

    by_id = {e["id"]: e for e in entries}
    k = str(kind or "speech").lower().strip()

    # Check if caller gave only a generic CSS hint like "sans-serif" or "serif"
    lower_tokens = [t.lower() for t in tokens]
    explicit_sans = "sans-serif" in lower_tokens and "serif" not in lower_tokens

    if k in ("shout", "sfx", "title"):
        pref = ["smiley_sans", "noto_sans_sc", "msyhbd", "simhei", "msyh", "chill_round"]
    elif k == "narration":
        pref = ["lxgw_wenkai", "noto_serif_sc", "simkai", "simsun", "ud_kyokasho_r", "chill_round"]
    elif k == "system_ui":
        pref = ["noto_sans_sc", "msyh", "deng", "simhei", "chill_round"]
    elif explicit_sans or (bold and not serif):
        pref = ["noto_sans_sc", "msyhbd" if bold else "msyh", "simhei", "chill_round"]
    elif not serif:
        pref = ["chill_round", "noto_sans_sc", "msyh", "simhei"]
    else:
        # Default commercial manga dialogue experience: ChillRoundM -> Noto Serif -> SimSun -> MSYH
        pref = ["chill_round", "noto_serif_sc", "simsun", "yumin", "lxgw_wenkai", "msyh"]

    for fid in pref:
        if fid in by_id:
            return by_id[fid]
    return entries[0]


def resolve_font_path(
    font_spec: str,
    *,
    bold: bool = False,
    serif: bool = True,
    kind: str = "speech",
) -> Path | None:
    """Intelligently match `font_spec` (id, css_family, filename, or legacy CSS stack) to a real font Path."""
    entry = resolve_font_entry(font_spec, bold=bold, serif=serif, kind=kind, fallback_to_default=True)
    if entry is None:
        return None
    p = Path(entry["file_path"])
    return p if p.is_file() else None


def get_default_lettering_fonts() -> dict[str, str]:
    """Return recommended default font IDs for speech, narration, and sfx/shout bubbles."""
    speech_e = resolve_font_entry("", kind="speech", serif=True, bold=False)
    narr_e = resolve_font_entry("", kind="narration", serif=True, bold=False)
    sfx_e = resolve_font_entry("", kind="sfx", serif=False, bold=True)
    return {
        "speech_font": speech_e["id"] if speech_e else "chill_round",
        "narration_font": narr_e["id"] if narr_e else "lxgw_wenkai",
        "sfx_font": sfx_e["id"] if sfx_e else "smiley_sans",
    }


def resolve_css_stack(font_spec: str, *, kind: str = "speech") -> str:
    """Normalize a font ID, CSS family, filename, or CSS stack into a browser-ready `fallback_stack`."""
    raw = str(font_spec or "").strip()
    if raw:
        matched = resolve_font_entry(raw, kind=kind, fallback_to_default=False)
        if matched is not None:
            return str(matched["fallback_stack"])
        # Preserve unrecognized custom CSS stack verbatim if caller explicitly supplied one
        return raw
    default_entry = resolve_font_entry("", kind=kind, fallback_to_default=True)
    if default_entry is not None:
        return str(default_entry["fallback_stack"])
    return '"Noto Serif SC", "SimSun", serif'


def canonical_font_id(font_spec: str) -> str:
    """Return canonical font ID if `font_spec` matches a registered font, else stripped input."""
    raw = str(font_spec or "").strip()
    if not raw:
        return ""
    matched = resolve_font_entry(raw, fallback_to_default=False)
    return str(matched["id"]) if matched is not None else raw
