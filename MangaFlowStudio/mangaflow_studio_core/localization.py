"""1-Click Multi-Language Global Localization Engine (`zh | en | ja | ko`) for MangaFlowStudio.

Provides non-destructive multi-language scene tracks (`active_language`, `available_languages`,
`bubbles[].translations`), optional LLM batch translation with an exact-match offline draft
fallback (zero API key required), automatic horizontal/vertical orientation & font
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
    """Never invent dialogue. Even dictionary hits remain drafts until reviewed."""
    src = str(text or "").strip()
    if target_lang == "zh" or not src:
        return src
    if glossary and src in glossary:
        return glossary[src]
    normalized = src.replace("！", "!").replace("？", "?")
    exact = _EXACT_MANGA_PHRASES.get(src) or _EXACT_MANGA_PHRASES.get(normalized)
    return (exact or {}).get(target_lang, src)


def _assess_track(bubbles: list[dict[str, Any]], lang: str) -> dict[str, Any]:
    """Recompute across pages so editing either side also clears obsolete duplicate flags."""
    sources: dict[str, set[str]] = {}
    for bubble in bubbles:
        tr = bubble["translations"]
        value = tr.get(lang, "").strip()
        if value:
            sources.setdefault(value, set()).add(tr.get("zh", "").strip())

    filled = verified = 0
    warnings: dict[str, int] = {}
    fallback_used = False
    for bubble in bubbles:
        tr = bubble["translations"]
        value = tr.get(lang, "").strip()
        quality = bubble.setdefault("translation_quality", {})
        source = quality.get(lang, {}).get("translation_source")
        if lang == "zh":
            source = "manual"
        elif source not in ("manual", "llm", "offline_fallback"):
            # Legacy tracks lack reliable provenance. Never count them as verified.
            source = "offline_fallback"
        reasons = []
        source_changed = bool(quality.get(lang, {}).get("source_changed"))
        if source_changed:
            reasons.append("中文原文已修改，请重新核对译文")
        if not value:
            reasons.append("缺少译文，请补译")
        else:
            filled += 1
            if source == "offline_fallback":
                fallback_used = True
                reasons.append("离线回退或来源未核实，草稿需人工校对")
            if lang != "zh":
                if len(sources[value]) > 1:
                    reasons.append("不同原文对应相同译文，请核对")
                han = sum(map(len, _CJK_RUN_RE.findall(value)))
                copied = value == tr.get("zh", "").strip()
                # Japanese naturally includes kanji. Check copied passages and kana density.
                if lang == "ja":
                    kana = len(re.findall(r"[\u3040-\u30ff]", value))
                    original = tr.get("zh", "")
                    retained = any(len(run) >= 4 and run in value for run in _CJK_RUN_RE.findall(original))
                    residual = retained or (han >= 4 and han > 3 * kana)
                else:
                    residual = han >= 2
                if residual or (copied and han):
                    reasons.append("疑似残留未译中文，请翻译或核对")
        if not reasons:
            verified += 1
        for reason in reasons:
            warnings[reason] = warnings.get(reason, 0) + 1
        quality[lang] = {"translation_source": source, "needs_review": bool(reasons), "warnings": reasons}
        if source_changed:
            quality[lang]["source_changed"] = True
        bubble.update(translation_source=source, needs_review=bool(reasons))

    return {
        "filled_count": filled, "verified_count": verified,
        "needs_review_count": len(bubbles) - verified,
        "fallback_used": fallback_used, "publish_ready": bool(bubbles) and verified == len(bubbles),
        "warnings": [f"{reason}（{count} 条）" for reason, count in warnings.items()],
    }


def _assess_project_track(
    projects_dir: Path, project_id: str, pages: list[int], scenes: dict[int, dict[str, Any]], lang: str,
) -> dict[str, Any]:
    """Include unchanged pages in duplicate checks without rewriting their scene revisions."""
    rows = []
    for page in pages:
        sc = scenes.get(page) or load_page_scene(projects_dir, project_id, page, refresh_panels=False)
        for b in sc.get("bubbles") or []:
            _ensure_bubble_translations(b, sc.get("active_language") or "zh")
            rows.append(b)
    result = _assess_track(rows, lang)
    for sc in scenes.values():
        active = sc.get("active_language") or "zh"
        if active != lang:
            for b in sc.get("bubbles") or []:
                _project_quality(b, active)
    return result


def _project_quality(bubble: dict[str, Any], lang: str) -> None:
    quality = (bubble.get("translation_quality") or {}).get(lang, {})
    bubble["translation_source"] = quality.get("translation_source", "manual" if lang == "zh" else "offline_fallback")
    bubble["needs_review"] = quality.get("needs_review", lang != "zh")


def _record_translation(bubble: dict[str, Any], lang: str, value: str, source: str) -> None:
    if lang == "zh" and value != bubble["translations"].get("zh"):
        for code, previous in bubble.get("translation_quality", {}).items():
            if code != "zh" and bubble["translations"].get(code):
                previous.update(source_changed=True, needs_review=True)
    bubble["translations"][lang] = value
    bubble.setdefault("translation_quality", {})[lang] = {"translation_source": source}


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
            return {str(k): str(v).strip() for k, v in raw.items() if isinstance(v, str) and v.strip()}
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
    if cur_text and current_lang not in trans and (current_lang == "zh" or "zh" not in trans):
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
    _project_quality(bubble, target_lang)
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
                    "translation_quality": copy.deepcopy(b.get("translation_quality") or {}),
                }
            )
        pages_out.append({"page": pg_num, "bubbles": b_rows})

    rows = [b for page in pages_out for b in page["bubbles"]]
    # Project the active track last for the per-bubble convenience fields.
    quality = {code: _assess_track(rows, code) for code in coverage if code != active_lang}
    quality[active_lang] = _assess_track(rows, active_lang)
    available = _collect_available_languages(scenes, active_lang)
    return {
        "ok": True,
        "project_id": project_id,
        "active_language": active_lang,
        "available_languages": available,
        "supported_languages": copy.deepcopy(SUPPORTED_LANGUAGES),
        "total_bubbles": total_bubbles,
        "language_coverage": coverage,
        "language_quality": quality,
        **quality[active_lang],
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
        target_pages = list(dict.fromkeys(req))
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
            prior = (b.get("translation_quality") or {}).get(lang, {})
            if zh_src and (prior.get("translation_source") != "manual" or prior.get("source_changed")):
                batch_items.append(
                    {
                        "id": f"p{pg_num}:{b.get('id')}",
                        "kind": str(b.get("kind") or "speech"),
                        "speaker": str(b.get("speaker") or ""),
                        "text": zh_src,
                    }
                )
        loaded_scenes[pg_num] = sc

    llm_map = _try_llm_batch_translate(batch_items, lang, llm_config, cast_glossary) if use_llm and lang != "zh" else None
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
            prior = (b.get("translation_quality") or {}).get(lang, {})
            existing = prior.get("translation_source")
            candidate = sanitize_bubble_text((llm_map or {}).get(key, ""), kind=bkind)
            if lang == "zh":
                out_text, source = zh_src, "manual"
            elif prior.get("source_changed") and tr.get(lang) and not candidate:
                # An outage cannot promote a stale translation or erase a previous manual edit.
                out_text, source = tr[lang], existing
            elif tr.get(lang) and ((existing == "manual" and not prior.get("source_changed")) or (existing == "llm" and not candidate)):
                out_text, source = tr[lang], existing
            elif candidate:
                out_text, source = candidate, "llm"
            else:
                out_text = _offline_translate_line(zh_src, lang, kind=bkind, glossary=cast_glossary)
                source = "offline_fallback"
            if not (prior.get("source_changed") and tr.get(lang) and not candidate):
                _record_translation(b, lang, out_text, source)
            translated_count += 1
            if activate:
                _apply_language_to_bubble_in_place(b, lang, text_override=out_text)
                b.pop("width", None)
                b.pop("height", None)

        if activate:
            sc["active_language"] = lang

    quality = _assess_project_track(projects_dir, project_id, all_page_nums, loaded_scenes, lang)
    for pg_num in target_pages:
        sc = loaded_scenes[pg_num]
        if activate:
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
                        "translation_quality": b["translation_quality"],
                        **b["translation_quality"][lang],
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
        **quality,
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

    nums = [int(pg.get("page") or 1) for pg in pages_meta]
    scenes = {n: load_page_scene(projects_dir, project_id, n, refresh_panels=True) for n in nums}
    quality = _assess_project_track(projects_dir, project_id, nums, scenes, lang)
    for pg_num, sc in scenes.items():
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
        **quality,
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

    _ensure_bubble_translations(target, sc_lang)
    clean_text = sanitize_bubble_text(str(text or ""), kind=str(target.get("kind") or "speech"))
    _record_translation(target, lang, clean_text, "manual")
    manifest = _read_json(pdir / "manifest.json") or {}
    nums = [int(pg.get("page") or 1) for pg in manifest.get("pages") or []]
    quality = _assess_project_track(projects_dir, project_id, nums or [page_num], {page_num: sc}, lang)

    avail = set(sc.get("available_languages") or ["zh"])
    avail.update({"zh", lang})
    sc["available_languages"] = [c for c in ("zh", "en", "ja", "ko") if c in avail]

    if lang == sc_lang:
        _apply_language_to_bubble_in_place(target, lang, text_override=clean_text)
        target.pop("width", None)
        target.pop("height", None)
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
        **quality,
        "scene": saved_sc,
        "page_image_url": page_image_url,
    }
