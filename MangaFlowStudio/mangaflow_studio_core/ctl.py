"""MangaFlowStudio Unified Command Bus CLI (`python -m mangaflow_studio_core.ctl`).

Auto-forwards to a running Desktop Daemon (live canvas sync!) or falls back to Headless mode.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from .commands import (
    COMMAND_SPEC_MAP,
    COMMAND_SPECS,
    CommandSpec,
    DaemonOrHeadlessClient,
    export_gemini_tools,
    export_mcp_tools,
    export_openai_tools,
)
from .event_bus import probe_live_daemon


_TOOL_HELP = {
    "project_list": "列出漫画工程、页格数量和导出状态。",
    "project_open": "查看工程内容并在桌面画布打开。",
    "project_create": "创建工程并保存剧本、设定和默认引擎。",
    "project_get_config": "读取剧本、角色、场景和渲染配置。",
    "project_update_config": "修改工程配置，保留已绘制页面。",
    "project_continue_pages": "沿用工程设定续画后续页面。",
    "page_regenerate": "按工程页码重新绘制指定页面。",
    "novel_to_manga": "将小说正文或本地文本文件改编成漫画。",
    "comic_to_manga": "将本地漫画重绘、上色或重新拼页，支持 PDF、MOBI、CBZ、EPUB 和图片。",
    "job_status": "查看任务进度，省略任务编号时列出最近任务。",
    "job_cancel": "取消指定的绘制任务。",
    "panel_get_params": "查看单格提示词、采样参数和历史版本。",
    "panel_update_params": "修改单格的绘制参数。",
    "panel_regenerate": "重新生成指定画格。",
    "panel_inpaint": "按遮罩和修改指令局部重绘。",
    "panel_rollback": "把画格恢复到指定历史版本。",
    "panel_bg_dedetail": "保留主体并简化背景细节。",
    "panel_visual_qa": "检查单格的视觉一致性和未核验维度。",
    "page_visual_qa": "汇总整页已绘制分格的视觉质检结果。",
    "panel_auto_repair": "根据质检结果修复单格。",
    "canvas_get_state": "读取画布、分格及气泡的位置与内容。",
    "bubble_add": "在指定画格添加文字气泡。",
    "bubble_update": "修改气泡文字或样式。",
    "bubble_move": "移动气泡和尾尖。",
    "bubble_delete": "删除指定气泡。",
    "page_reletter": "重新安排一页的文字和气泡。",
    "project_set_lettering_font": "设置工程排字字体。",
    "page_compose": "合成画格和文字图层。",
    "page_export_pdf": "导出漫画 PDF。",
    "page_snapshot": "获取整页预览。",
    "panel_snapshot": "获取单格预览。",
    "catalog_models": "查看可用模型、推荐引擎及风格预设。",
    "pipeline_status": "查看工程各阶段进度和原书页码。",
    "step_bible_extract": "从剧本提取角色与场景设定。",
    "step_ref_generate": "生成角色或场景参考图。",
    "step_adaptation_outline": "按目标篇幅规划改编大纲。",
    "step_storyboard_plan": "只规划分镜和分页，暂不绘图。",
    "step_storyboard_update": "修改指定页的分镜或版式。",
    "step_prompts_compile": "将分镜设定编译为绘图提示词。",
    "step_postprocess": "执行画面后处理和合页。",
    "step_qa_validate": "检查工程排版及绘制问题。",
    "project_audit_continuity": "检查跨格剧情和角色连续性。",
    "lora_recommend": "根据工程风格推荐 LoRA。",
    "lora_download": "下载所选 LoRA。",
    "character_template_list": "列出角色模板。",
    "character_template_save": "将角色设定保存为模板。",
    "character_template_apply": "把已有角色模板应用到工程。",
    "characters_drift_lint": "检查角色设定漂移。",
    "pro_preset_list": "查看专业绘制预设。",
    "project_apply_pro_preset": "应用工程绘制预设。",
    "page_export_webtoon": "导出纵向滚动条漫。",
    "page_export_cbz": "导出漫画 CBZ 压缩包。",
    "project_visual_qa": "汇总全书视觉质检与待修画格。",
    "page_smart_bubbles": "为整页智能安排气泡。",
    "page_auto_repair": "修复指定页中存在问题的画格。",
    "studio_doctor": "检查工作台运行环境和素材可用性。",
    "sfx_preset_list": "查看拟声词文字样式。",
    "panel_set_fx": "设置画格特效图层。",
    "page_add_sticker": "为页面添加贴纸。",
    "page_delete_sticker": "移除指定贴纸。",
    "page_apply_layout_template": "为页面套用分格模板。",
    "page_swap_panels": "交换同一页的两个画格。",
    "page_update_style": "修改单页样式。",
    "director_chips_catalog": "查看可用导演指令。",
    "panel_apply_director_chips": "把导演指令应用到单格。",
    "panel_compare_versions": "比较画格的两个版本。",
    "project_animatic_timeline": "查看动态分镜时间线。",
    "page_export_animatic_html": "导出动态分镜 HTML。",
    "project_localization_status": "查看各语种填充率、校对状态及发布风险。",
    "project_localize_pages": "批量翻译气泡，离线草稿需要人工校对。",
    "project_set_language": "切换全书语言轨道，选择 zh 可回到中文。",
    "project_update_translation": "人工校对指定气泡的译文。",
    "vram_status": "查看显存使用状况。",
    "vram_release": "释放本地绘图引擎显存。",
    "vram_set_policy": "配置空闲显存回收策略。",
    "gflow_status": "查看视频服务连接状态。",
    "animatic_voice_cast": "查看动态分镜的角色配音表。",
    "animatic_set_voice_cast": "设置角色配音。",
    "project_export_animatic_mp4": "导出动态分镜 MP4。",
    "animatic_beat_gflow_video": "为指定分镜生成视频片段。",
    "animatic_list_clips": "列出已有视频片段。",
    "animatic_list_living_panels": "列出动态画格。",
    "animatic_set_living_panel": "设置画格动态效果。",
    "list_redraw_modes": "查看重绘模式及版式选项。",
    "comic_source_inspect": "检查原漫画格式和页数。",
    "project_source_page_info": "查看对照图、原书页码与工程页码。",
    "animatic_auto_populate_living_panels": "自动配置动态画格。",
    "bgm_list_presets": "查看背景音乐预设。",
    "project_studio_telemetry": "查看工程运行统计。",
    "page_ambient_palette": "提取页面氛围色板。",
    "page_audio_waveform": "查看页面音轨波形。",
    "project_export_collector_bundle": "导出作品收藏包。",
    "project_export_share_poster": "生成作品分享海报。",
    "sfx_list_presets": "列出音效预设。",
    "animatic_panel_layers": "查看动态分镜图层。",
    "style_lock_get": "读取画风锁定设置。",
    "style_lock_update": "更新画风锁定设置。",
    "style_coherence_audit": "检查全书画风偏差。",
    "style_harmonize_pages": "统一指定页面的画风。",
    "workflow_guide": "获取创作确认闸口指南、题材模型与 LoRA 推荐及 Agent 交互模板。",
    "workflow_gate_status": "查看工程当前的阶段确认闸口配置与待确认节点。",
    "workflow_gate_confirm": "确认指定创作闸口、调整暂停节点或开启免确认全自动执行。",
    "style_template_list": "列出 12 套主流内置画风模板与用户自定义画风模板（含本机安装状态与可选下载升级项）。",
    "style_template_get": "查看指定画风模板的完整 3 轨提示词、模型/LoRA 配方与推荐扩展下载。",
    "style_template_create": "新建并保存便携式自定义画风模板。",
    "style_template_update": "修改自定义画风模板（内置模板为只读，请先克隆）。",
    "style_template_delete": "删除自定义画风模板。",
    "style_template_clone": "复制任意内置或自定义画风模板生成可编辑副本。",
    "style_template_save_from_project": "将当前工程的画风、模型/LoRA、提示词与字体保存为可复用画风模板。",
    "style_template_apply": "将画风模板一键套用到工程并同步 3 轨提示词、引擎/LoRA 与商用字体。",
}

_FIELD_HELP = {
    "title": "作品标题", "project_id": "工程标识", "panel_id": "画格标识", "page": "工程页码，从 1 起",
    "inputs": "原漫画文件或图片目录路径列表", "source_inputs": "原漫画文件或图片路径列表",
    "page_start": "起始原书页码，从 1 起", "page_end": "截止原书页码，包含该页",
    "page_range": "优先于起止页，如 10-11 或 2,4,7-9", "panels_per_page": "重新拼页时每页容纳的画格数",
    "redraw_layout_mode": "preserve 保留原分格，repanel 多帧拼页，recompose 重构构图",
    "fidelity": "原图保真度，数值越大越忠于原图", "redraw_mode": "重绘方式", "planner_mode": "分镜规划方式",
    "style": "画风预设", "architecture": "绘图架构", "provider": "生图后端", "model": "模型名称",
    "auto_visual_qa": "绘制后检查画面", "story": "小说正文", "source_path": "本地源文件路径",
    "auto_approve": "是否免确认全自动执行（仅在用户明确表示无需确认时设为 true）",
    "user_confirmed": "用户是否已确认前置闸口（范围/画风/模型/LoRA/人设/定妆图）",
    "pause_at_gates": "需要暂停确认的闸口 ID 列表",
    "confirm_gate": "要确认放行的单个闸口 ID", "confirm_gates": "批量确认放行的闸口 ID 列表",
    "workflow_gates": "可选的人机确认闸口配置（auto_approve / pause_at_gates）",
    "template_id": "画风模板 ID（如 healing_watercolor_moss）",
    "style_template_id": "可选画风模板 ID，自动注入 3 轨提示词、基模/LoRA 与字体",
    "style_prompt_natural": "MOSS / 云端自然语言画风描述（Track A）",
    "style_tags_danbooru": "Anima / SDXL Danbooru 画风标签（Track B）",
    "style_negative_prompt": "画风专属防漂移负向词（Track C）",
    "is_anime_like": "是否属于日漫/动漫介质（美漫/欧漫/厚涂设 false）",
}

_SAMPLE_VALUES = {
    "project_id": "demo", "title": "试读", "inputs": ["book.cbz"], "path": "book.cbz",
    "panel_id": "p1_1", "panel_a_id": "p1_1", "panel_b_id": "p1_2", "bubble_id": "b1",
    "text": "你好", "prompt": "修复衣袖", "pages": [1], "version_b": 2, "language": "en", "target_lang": "en",
    "template_id": "healing_watercolor_moss", "name": "我的水彩画风",
}


def _parameter_info(field: dict[str, Any]) -> str:
    options = field.get("anyOf") or [field]
    types = []
    for option in options:
        kind = option.get("type") or option.get("$ref", "object").split("/")[-1]
        if kind == "array":
            kind = f"array<{_parameter_info(option.get('items', {}))}>"
        if option.get("enum"):
            kind += " 枚举 " + " | ".join(map(str, option["enum"]))
        if "minimum" in option or "maximum" in option:
            kind += f" [{option.get('minimum', '-∞')}, {option.get('maximum', '∞')}]"
        types.append(kind)
    return " / ".join(types)


def _tool_help(spec: CommandSpec) -> str:
    schema = spec.schema_model.model_json_schema()
    required = set(schema.get("required") or [])
    rows = ["核心参数（JSON）"]
    example = {}
    for name, field in schema.get("properties", {}).items():
        info = _parameter_info(field)
        detail = _FIELD_HELP.get(name, field.get("description", ""))
        if name == "pages" and spec.name == "comic_to_manga":
            detail = "页数上限，拼页时与 panels_per_page 配合使用"
        if name in required:
            status = "必填"
            fallback = {"integer": 1, "number": 0.5, "array": [], "object": {}, "boolean": True}
            candidate = (field.get("enum") or [fallback.get(field.get("type"), "demo")])[0]
            example[name] = _SAMPLE_VALUES.get(name, candidate)
        else:
            default = field.get("default", [] if field.get("type") == "array" else None)
            status = "可选，默认值 " + json.dumps(default, ensure_ascii=False)
        rows.append(f"  {name}  {info}  {status}  {detail}".rstrip())
    if not schema.get("properties"):
        rows.append("  无需参数")
    if spec.name == "novel_to_manga":
        example.update(story="她在宿舍里敲着键盘。", planner_mode="offline")

    def command(data: dict[str, Any]) -> str:
        encoded = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        return f"  mangaflow-studio-ctl {spec.name} --args-json '{encoded}'"

    rows.extend(["", "最小示例（请替换工程标识和本地路径）", command(example)])
    if spec.name == "comic_to_manga":
        rows.extend([
            "", "范围分页，原书 P10 至 P11 各保留一页",
            command({**example, "page_range": "10-11", "pages": 2, "redraw_layout_mode": "preserve"}),
            "四帧拼一页，使用四张独立图片",
            command({"title": "四帧", "inputs": ["01.png", "02.png", "03.png", "04.png"],
                     "pages": 1, "redraw_layout_mode": "repanel", "panels_per_page": 4}),
        ])
    return "\n".join(rows)


class _ToolParser(argparse.ArgumentParser):
    # Resolve only the requested tool's schema. Normal invocations stay inexpensive.
    spec: CommandSpec | None = None

    def format_help(self) -> str:
        if self.spec is not None:
            self.epilog = _tool_help(self.spec)
        return super().format_help()


def _coerce_cli_value(raw: str) -> Any:
    low = raw.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in ("null", "none"):
        return None
    if (raw.startswith("{") and raw.endswith("}")) or (raw.startswith("[") and raw.endswith("]")):
        try:
            return json.loads(raw)
        except Exception:
            return raw
    try:
        if "." in raw:
            return float(raw)
        return int(raw)
    except ValueError:
        return raw


def _parse_kv_unknown(unknown: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    i = 0
    while i < len(unknown):
        tok = unknown[i]
        if tok.startswith("--"):
            key = tok[2:].replace("-", "_")
            if "=" in key:
                k, v = key.split("=", 1)
                out[k] = _coerce_cli_value(v)
            elif i + 1 < len(unknown) and not unknown[i + 1].startswith("--"):
                out[key] = _coerce_cli_value(unknown[i + 1])
                i += 1
            else:
                out[key] = True
        i += 1
    return out


async def _run_async(args: argparse.Namespace, unknown: list[str]) -> int:
    if args.cmd == "daemon-status":
        info = await probe_live_daemon()
        print(json.dumps({"running": bool(info), "daemon": info}, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "list-tools":
        fmt = args.format
        if fmt == "openai":
            print(json.dumps(export_openai_tools(), ensure_ascii=False, indent=2))
        elif fmt == "gemini":
            print(json.dumps(export_gemini_tools(), ensure_ascii=False, indent=2))
        elif fmt == "mcp":
            print(json.dumps(export_mcp_tools(), ensure_ascii=False, indent=2))
        else:
            for spec in COMMAND_SPECS:
                print(f"{spec.name:<22} [{spec.category:<8}] {spec.description}")
        return 0

    if args.cmd == "call":
        tool_name = args.tool
        call_args = json.loads(args.args_json) if args.args_json else {}
        call_args.update(_parse_kv_unknown(unknown))
    elif args.cmd in COMMAND_SPEC_MAP:
        tool_name = args.cmd
        call_args = json.loads(args.args_json) if getattr(args, "args_json", None) else {}
        call_args.update(_parse_kv_unknown(unknown))
    else:
        print(json.dumps({"ok": False, "error": f"Unknown command: {args.cmd}"}, ensure_ascii=False))
        return 2

    client = DaemonOrHeadlessClient(
        projects_dir=Path(args.projects_dir) if args.projects_dir else None,
        comfy_url=args.comfyui,
        force_headless=bool(args.headless),
        origin="cli",
    )
    try:
        res = await client.invoke(tool_name, call_args)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        print(json.dumps({"ok": False, "name": tool_name, "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1
    finally:
        await client.close()


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
            sys.stderr.reconfigure(encoding="utf-8")
        except Exception:
            pass

    parser = argparse.ArgumentParser(prog="mangaflow-studio-ctl", description="MangaFlowStudio Unified Command Bus CLI")
    parser.add_argument("--projects-dir", default=None, help="Override mangaflow_outputs directory")
    parser.add_argument("--comfyui", default="http://127.0.0.1:8088", help="ComfyUI base URL")
    parser.add_argument("--headless", action="store_true", help="Force local headless execution")

    sub = parser.add_subparsers(dest="cmd", required=True, parser_class=_ToolParser)
    sub.add_parser("daemon-status", help="Check whether a live MangaFlowStudio Desktop Daemon is running")

    p_lt = sub.add_parser("list-tools", help="List available commands or export Function Calling / MCP schemas")
    p_lt.add_argument("--format", choices=["table", "openai", "gemini", "mcp"], default="table")

    p_call = sub.add_parser("call", help="Invoke any studio command by name")
    p_call.add_argument("tool", choices=list(COMMAND_SPEC_MAP.keys()))
    p_call.add_argument("--args-json", default="", help="JSON object of arguments")

    for spec in COMMAND_SPECS:
        description = _TOOL_HELP.get(spec.name, spec.description)
        p = sub.add_parser(spec.name, help=description, description=description,
                           formatter_class=argparse.RawDescriptionHelpFormatter)
        p.spec = spec
        p.add_argument("--args-json", default="", help="以 JSON 对象传入参数，示例见下方")

    args, unknown = parser.parse_known_args(argv)
    return asyncio.run(_run_async(args, unknown))


if __name__ == "__main__":
    raise SystemExit(main())
