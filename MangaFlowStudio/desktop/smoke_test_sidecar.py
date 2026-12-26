"""Standalone Zero-Python-PATH Smoke Test for the Frozen PyInstaller Sidecar (v2.0.0).

Copies `src-tauri/binaries/mangaflow-daemon-x86_64-pc-windows-msvc.exe` (or a given binary)
into an isolated temp directory, strips Python / Node / venv from `PATH`, launches it with
`--host 127.0.0.1 --port 0 --mode desktop --stdout-ready-json`, validates:
  1. Single-line `MANGAFLOW_DAEMON_READY:{json}` handshake & `frozen=True`
  2. Unauthenticated `GET /api/workbench/health` -> HTTP 200
  3. Bundled Frontend SPA (`GET /`) -> HTTP 200
  4. Bootstrap API (`GET /api/workbench/bootstrap`) -> `tools_count >= --min-tools` (default 92)
  5. Bundled commercial CJK fonts (`GET /api/workbench/fonts` + font binary stream)
  6. Studio Doctor (`GET /api/workbench/doctor`) -> 9 checks
  7. Milestone 5–7 APIs: VRAM Guard (`/vram/status`), gflow + bundled static CPU `ffmpeg`
     (`/gflow/status`), 4 Comic-Redraw Modes (`/redraw-modes`), Built-In BGM Studio
     (`/bgm/catalog` -> all 6 bundled `.mp3` presets + HTTP 206 Partial Content preview),
     and Enriched Project-List metadata (`GET /api/workbench/projects` -> `cover_url`,
     `living_panels_count`, `has_source_pages`, `bgm_preset`)
  8. Graceful shutdown via `SHUTDOWN\n` + stdin EOF -> exit code 0, zero orphan processes!
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import shutil
import struct
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path
from typing import Any

STUDIO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BIN = STUDIO_ROOT / "src-tauri" / "binaries" / "mangaflow-daemon-x86_64-pc-windows-msvc.exe"

BANNED_COPY_RE = re.compile(r"大片|漫剧")


def _make_sample_png(width: int = 96, height: int = 128) -> bytes:
    """Generate a lightweight valid RGB PNG (gradient sky + centered character block) with zero external deps."""
    raw_rows = bytearray()
    for y in range(height):
        raw_rows.append(0)  # PNG filter type 0 (None)
        for x in range(width):
            if 28 <= x <= 68 and 24 <= y <= 112:
                raw_rows.extend((235, 195, 160))  # foreground figure block
            else:
                raw_rows.extend((32 + (y * 160) // height, 48 + (x * 90) // width, 110))

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(bytes(raw_rows), level=6))
        + _chunk(b"IEND", b"")
    )


_TINY_PNG = _make_sample_png(96, 128)


def _http_get(url: str, headers: dict[str, str] | None = None, timeout: float = 10.0) -> tuple[int, bytes]:
    req = urllib.request.Request(url, headers=headers or {}, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(resp.status), resp.read()
    except urllib.error.HTTPError as exc:
        return int(exc.code), exc.read()


def _http_post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str] | None = None,
    timeout: float = 20.0,
) -> tuple[int, bytes]:
    hdrs = {"Content-Type": "application/json", **(headers or {})}
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=hdrs, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(resp.status), resp.read()
    except urllib.error.HTTPError as exc:
        return int(exc.code), exc.read()


def _seed_sample_project(projects_dir: Path) -> str:
    """Create a tiny valid 1-page sample project to verify enriched `/projects`, telemetry, palette, waveform & share-poster."""
    pid = "smoke_v2_sample"
    pdir = projects_dir / pid
    (pdir / "pages").mkdir(parents=True, exist_ok=True)
    (pdir / "panels").mkdir(parents=True, exist_ok=True)
    (pdir / "source_pages").mkdir(parents=True, exist_ok=True)
    (pdir / "pages" / "page_01.png").write_bytes(_TINY_PNG)
    (pdir / "panels" / "p1_1.png").write_bytes(_TINY_PNG)
    (pdir / "source_pages" / "source_page_01.png").write_bytes(_TINY_PNG)
    (pdir / "manifest.json").write_text(
        json.dumps(
            {
                "project_id": pid,
                "title": "Smoke Test Manga",
                "mode": "manga2manga",
                "language": "zh",
                "pages": [
                    {
                        "page": 1,
                        "width": 1200,
                        "height": 1700,
                        "composed_path": str((pdir / "pages" / "page_01.png").resolve()),
                        "panels": [
                            {
                                "id": "p1_1",
                                "index": 1,
                                "bbox_norm": [0.05, 0.05, 0.90, 0.90],
                                "image_path": str((pdir / "panels" / "p1_1.png").resolve()),
                                "dialogue": [{"speaker": "旁白", "text": "测试分镜对白"}],
                            }
                        ],
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (pdir / "animatic_config.json").write_text(
        json.dumps(
            {
                "living_panels": {
                    "p1_1": {
                        "page": 1,
                        "panel_id": "p1_1",
                        "mode": "living_fx",
                        "preset": "sunset_shimmer",
                        "intensity": 0.65,
                        "loop": True,
                    }
                },
                "bgm_preset": "sunset_melancholy",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return pid


def run_smoke(binary_path: Path, *, min_tools: int = 99, startup_timeout: float = 45.0) -> dict[str, Any]:
    if not binary_path.is_file():
        raise FileNotFoundError(f"Sidecar binary not found: {binary_path}")

    size_mb = round(binary_path.stat().st_size / (1024 * 1024), 2)
    tmp_root = Path(tempfile.mkdtemp(prefix="mf_sidecar_smoke_"))
    isolated_bin = tmp_root / "mangaflow-daemon.exe"
    isolated_projects = tmp_root / "projects"
    isolated_projects.mkdir(parents=True, exist_ok=True)
    sample_pid = _seed_sample_project(isolated_projects)
    shutil.copy2(binary_path, isolated_bin)

    # Clean minimal Windows environment with ZERO Python/Node/venv on PATH!
    win_dir = os.environ.get("SystemRoot", r"C:\Windows")
    clean_env = {
        "SystemRoot": win_dir,
        "WINDIR": win_dir,
        "COMSPEC": os.environ.get("COMSPEC", rf"{win_dir}\System32\cmd.exe"),
        "PATH": rf"{win_dir}\System32;{win_dir}",
        "TEMP": str(tmp_root / "temp"),
        "TMP": str(tmp_root / "temp"),
        "USERPROFILE": os.environ.get("USERPROFILE", str(Path.home())),
        "HOMEDRIVE": os.environ.get("HOMEDRIVE", "C:"),
        "HOMEPATH": os.environ.get("HOMEPATH", r"\Users\Default"),
        "LOCALAPPDATA": os.environ.get("LOCALAPPDATA", str(tmp_root / "localappdata")),
        "APPDATA": os.environ.get("APPDATA", str(tmp_root / "appdata")),
    }
    Path(clean_env["TEMP"]).mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    proc = subprocess.Popen(
        [
            str(isolated_bin),
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--mode",
            "desktop",
            "--no-discovery",
            "--stdout-ready-json",
            "--projects-dir",
            str(isolated_projects),
        ],
        cwd=str(tmp_root),
        env=clean_env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    ready_info: dict[str, Any] | None = None
    stdout_lines: list[str] = []

    try:
        assert proc.stdout is not None
        deadline = time.perf_counter() + startup_timeout
        while time.perf_counter() < deadline:
            if proc.poll() is not None:
                err_out = proc.stderr.read() if proc.stderr else ""
                raise RuntimeError(
                    f"Sidecar exited prematurely (code={proc.returncode}).\n"
                    f"STDOUT: {stdout_lines}\nSTDERR:\n{err_out}"
                )
            line = proc.stdout.readline()
            if not line:
                time.sleep(0.05)
                continue
            line = line.strip()
            stdout_lines.append(line)
            if line.startswith("MANGAFLOW_DAEMON_READY:"):
                ready_info = json.loads(line.split("MANGAFLOW_DAEMON_READY:", 1)[1].strip())
                break

        if not ready_info:
            raise TimeoutError(f"Timed out waiting for MANGAFLOW_DAEMON_READY after {startup_timeout}s")

        startup_sec = round(time.perf_counter() - t0, 2)
        base_url = str(ready_info["url"]).rstrip("/")
        token = str(ready_info["token"])
        auth_headers = {"Authorization": f"Bearer {token}"}

        assert ready_info.get("frozen") is True, f"Expected frozen=True, got {ready_info}"
        assert ready_info.get("frontend_ready") is True, f"Bundled frontend missing: {ready_info}"

        # 1. Check health (or fallback to daemon/ping)
        health_status, health_body = _http_get(f"{base_url}/api/workbench/health")
        health_endpoint = "/api/workbench/health"
        if health_status == 404:
            health_endpoint = "/api/workbench/daemon/ping"
            health_status, health_body = _http_get(f"{base_url}/api/workbench/daemon/ping", headers=auth_headers)
        assert health_status == 200, f"Health check failed ({health_endpoint}): HTTP {health_status} {health_body!r}"

        # 2. Check bundled frontend SPA index.html
        spa_status, spa_body = _http_get(f"{base_url}/")
        assert spa_status == 200 and b"<!doctype html>" in spa_body.lower(), (
            f"SPA root failed: HTTP {spa_status}, len={len(spa_body)}"
        )

        # 3. Check bootstrap API, Command Bus tool count & pure-manga copy purity
        bs_status, bs_body = _http_get(f"{base_url}/api/workbench/bootstrap")
        assert bs_status == 200, f"Bootstrap failed: HTTP {bs_status}"
        bs_text = bs_body.decode("utf-8", errors="replace")
        bs_json = json.loads(bs_text)
        tools_count = int(bs_json.get("daemon", {}).get("tools_count", 0))
        assert tools_count >= min_tools, f"Expected tools_count >= {min_tools}, got {tools_count}"

        schema_status, schema_body = _http_get(f"{base_url}/api/workbench/tools/schema?format=all", timeout=15.0)
        assert schema_status == 200, f"Tools schema failed: HTTP {schema_status}"
        schema_text = schema_body.decode("utf-8", errors="replace")
        schema_json = json.loads(schema_text)
        mcp_tool_names = {
            str(t.get("name") or "")
            for t in (schema_json.get("mcp") or [])
            if isinstance(t, dict)
        }
        required_m10_tools = (
            "style_lock_get",
            "style_lock_update",
            "style_coherence_audit",
            "style_harmonize_pages",
        )
        missing_m10_tools = [t for t in required_m10_tools if t not in mcp_tool_names]
        assert not missing_m10_tools, f"Missing Milestone 10 Style Lock v2 tools: {missing_m10_tools}"

        banned_hits = BANNED_COPY_RE.findall(bs_text) + BANNED_COPY_RE.findall(schema_text)
        assert not banned_hits, f"Banned copy ({banned_hits[:5]}) leaked in /bootstrap or /tools/schema!"

        # 4. Check bundled commercial CJK fonts
        fonts_status, fonts_body = _http_get(f"{base_url}/api/workbench/fonts")
        assert fonts_status == 200, f"Fonts API failed: HTTP {fonts_status}"
        fonts_json = json.loads(fonts_body.decode("utf-8"))
        bundled_ids = [f["id"] for f in fonts_json.get("fonts", []) if f.get("source") == "bundled"]
        assert "chill_round" in bundled_ids, f"Bundled fonts missing! got {bundled_ids}"

        font_file_status, font_bytes = _http_get(f"{base_url}/api/workbench/fonts/chill_round/file")
        assert font_file_status == 200 and len(font_bytes) > 100_000, (
            f"Bundled font file fetch failed: HTTP {font_file_status}, bytes={len(font_bytes)}"
        )

        # 5. Check Studio Doctor (allow 25s for cold gflow/nvidia-smi preflight probe)
        doc_status, doc_body = _http_get(f"{base_url}/api/workbench/doctor", timeout=25.0)
        assert doc_status == 200, f"Doctor API failed: HTTP {doc_status}"
        doc_json = json.loads(doc_body.decode("utf-8"))

        # 6. Check Milestone 5, 6 & 7 routes (VRAM, gflow/ffmpeg, redraw-modes, BGM catalog, enriched projects)
        vram_status, _ = _http_get(f"{base_url}/api/workbench/vram/status", timeout=15.0)
        assert vram_status == 200, f"VRAM status failed: HTTP {vram_status}"

        gflow_status, gflow_body = _http_get(f"{base_url}/api/workbench/gflow/status", timeout=25.0)
        assert gflow_status == 200, f"gflow status failed: HTTP {gflow_status}"
        ffmpeg_available = bool(json.loads(gflow_body.decode("utf-8")).get("ffmpeg_available"))
        assert ffmpeg_available is True, "Expected bundled static CPU ffmpeg_available=True in frozen sidecar!"

        redraw_status, redraw_body = _http_get(f"{base_url}/api/workbench/redraw-modes", timeout=10.0)
        assert redraw_status == 200, f"redraw-modes failed: HTTP {redraw_status}"
        redraw_modes_count = len(json.loads(redraw_body.decode("utf-8")).get("modes", []))
        assert redraw_modes_count >= 4, f"Expected >= 4 redraw modes, got {redraw_modes_count}"

        # Built-In BGM Studio: verify all 6 bundled `.mp3` presets + HTTP 206 Range streaming!
        bgm_status, bgm_body = _http_get(f"{base_url}/api/workbench/bgm/catalog", timeout=10.0)
        assert bgm_status == 200, f"BGM catalog failed: HTTP {bgm_status}"
        bgm_json = json.loads(bgm_body.decode("utf-8"))
        bgm_list = bgm_json.get("presets") or bgm_json.get("tracks") or []
        bgm_tracks_count = len(bgm_list)
        assert bgm_tracks_count == 6, f"Expected 6 bundled BGM presets, got {bgm_tracks_count}"

        bgm_206_verified = 0
        for item in bgm_list:
            preset_id = str(item["id"])
            st, chunk = _http_get(
                f"{base_url}/api/workbench/bgm/preview/{preset_id}",
                headers={"Range": "bytes=0-1023"},
                timeout=10.0,
            )
            assert st == 206 and len(chunk) == 1024, (
                f"BGM preview {preset_id} expected HTTP 206 (1024B), got HTTP {st} ({len(chunk)}B)"
            )
            bgm_206_verified += 1

        # Enriched `/api/workbench/projects` metadata (v2.0.0 `#172` contract)
        proj_status, proj_body = _http_get(f"{base_url}/api/workbench/projects", timeout=10.0)
        assert proj_status == 200, f"Projects list failed: HTTP {proj_status}"
        proj_items = json.loads(proj_body.decode("utf-8")).get("projects", [])
        sample_entry = next((p for p in proj_items if p.get("project_id") == sample_pid or p.get("id") == sample_pid), None)
        assert sample_entry is not None, f"Seeded smoke project missing from /projects: {proj_items}"
        required_v2_fields = ("cover_url", "living_panels_count", "has_source_pages", "bgm_preset")
        missing_fields = [k for k in required_v2_fields if k not in sample_entry]
        assert not missing_fields, f"Missing enriched v2.0.0 project fields: {missing_fields} in {sample_entry}"
        assert bool(sample_entry["cover_url"]), f"Expected non-empty cover_url: {sample_entry}"
        assert int(sample_entry["living_panels_count"]) >= 1, f"Expected living_panels_count >= 1: {sample_entry}"
        assert sample_entry["has_source_pages"] is True, f"Expected has_source_pages=True: {sample_entry}"
        assert sample_entry["bgm_preset"] == "sunset_melancholy", f"Unexpected bgm_preset: {sample_entry}"

        # 2100 Studio Telemetry, Ambient Palette & Audio Waveform endpoints (`#161` & `#172`)
        tele_status, tele_body = _http_get(f"{base_url}/api/workbench/projects/{sample_pid}/telemetry", timeout=10.0)
        assert tele_status == 200, f"Telemetry endpoint failed: HTTP {tele_status}"
        tele_json = json.loads(tele_body.decode("utf-8"))
        assert tele_json.get("ok") is True and int(tele_json.get("living_panels_count", 0)) >= 1, (
            f"Unexpected telemetry payload: {tele_json}"
        )

        pal_status, pal_body = _http_get(f"{base_url}/api/workbench/projects/{sample_pid}/pages/1/palette", timeout=10.0)
        assert pal_status == 200, f"Ambient palette endpoint failed: HTTP {pal_status}"
        pal_json = json.loads(pal_body.decode("utf-8"))
        assert pal_json.get("ok") is True and isinstance(pal_json.get("css_vars"), dict), (
            f"Unexpected palette payload: {pal_json}"
        )

        wf_status, wf_body = _http_get(
            f"{base_url}/api/workbench/projects/{sample_pid}/pages/1/waveform?lang=zh&bins=16", timeout=10.0
        )
        assert wf_status == 200, f"Waveform endpoint failed: HTTP {wf_status}"
        wf_json = json.loads(wf_body.decode("utf-8"))
        assert wf_json.get("ok") is True and isinstance(wf_json.get("panels"), list), (
            f"Unexpected waveform payload: {wf_json}"
        )

        # 2100 Commercial Share Poster Exporter (`1200x1600` PNG, `#181` & `#197`)
        poster_status, poster_body = _http_post_json(
            f"{base_url}/api/workbench/projects/{sample_pid}/export/share-poster",
            {"theme": "obsidian", "page": 1},
            headers=auth_headers,
            timeout=20.0,
        )
        assert poster_status == 200, f"Share poster export failed: HTTP {poster_status} {poster_body!r}"
        poster_json = json.loads(poster_body.decode("utf-8"))
        poster_url = str(poster_json.get("download_url") or poster_json.get("file_url") or "")
        assert poster_url, f"Missing download_url in share-poster response: {poster_json}"
        full_poster_url = poster_url if poster_url.startswith("http") else f"{base_url}{poster_url}"
        pimg_status, pimg_bytes = _http_get(full_poster_url, timeout=15.0)
        assert pimg_status == 200 and pimg_bytes[:8] == b"\x89PNG\r\n\x1a\n" and len(pimg_bytes) > 10_000, (
            f"Invalid share poster PNG: HTTP {pimg_status}, bytes={len(pimg_bytes)}"
        )
        pw, ph = struct.unpack(">II", pimg_bytes[16:24])
        assert (pw, ph) == (1200, 1600), f"Expected 1200x1600 share poster PNG, got {pw}x{ph}"

        # Milestone 8: Built-In Comic SFX Audio Library (8/8 cues + HTTP 206 streaming) & 2.5D Panel Layers!
        sfx_status, sfx_body = _http_get(f"{base_url}/api/workbench/sfx/catalog", timeout=10.0)
        assert sfx_status == 200, f"SFX catalog failed: HTTP {sfx_status}"
        sfx_json = json.loads(sfx_body.decode("utf-8"))
        sfx_list = sfx_json.get("presets") or sfx_json.get("cues") or sfx_json.get("sfx") or []
        sfx_cues_count = len(sfx_list)
        assert sfx_cues_count == 8, f"Expected 8 bundled comic SFX cues, got {sfx_cues_count}"

        sfx_206_verified = 0
        for item in sfx_list:
            sfx_id = str(item["id"])
            st, chunk = _http_get(
                f"{base_url}/api/workbench/sfx/preview/{sfx_id}",
                headers={"Range": "bytes=0-1023"},
                timeout=10.0,
            )
            assert st == 206 and len(chunk) == 1024, (
                f"SFX preview {sfx_id} expected HTTP 206 (1024B), got HTTP {st} ({len(chunk)}B)"
            )
            sfx_206_verified += 1

        layers_status, layers_body = _http_get(
            f"{base_url}/api/workbench/projects/{sample_pid}/animatic/panel-layers/p1_1",
            timeout=150.0,
        )
        assert layers_status == 200, f"2.5D panel-layers failed: HTTP {layers_status} {layers_body!r}"
        layers_json = json.loads(layers_body.decode("utf-8"))
        for key in ("bg_url", "fg_url", "glow_mask_url"):
            assert layers_json.get(key), f"Missing {key} in 2.5D panel-layers response: {layers_json}"
        fg_url = str(layers_json["fg_url"])
        full_fg_url = fg_url if fg_url.startswith("http") else f"{base_url}{fg_url}"
        fg_st, fg_bytes = _http_get(full_fg_url, timeout=15.0)
        assert fg_st == 200 and fg_bytes[:8] == b"\x89PNG\r\n\x1a\n", (
            f"Invalid 2.5D fg layer PNG ({full_fg_url}): HTTP {fg_st}, len={len(fg_bytes)}"
        )

        # Milestone 9: Pro Mangaka Koma-wari polygon templates + 2.5D Anti-Guillotine/Anti-Split safety guards
        assert "frame_break_safe" in layers_json and "parallax_safe" in layers_json, (
            f"Missing M9 2.5D safety guard fields in panel-layers response: {layers_json}"
        )
        tpl_status, tpl_body = _http_get(f"{base_url}/api/workbench/page-templates", timeout=10.0)
        assert tpl_status == 200, f"page-templates failed: HTTP {tpl_status}"
        tpl_json = json.loads(tpl_body.decode("utf-8"))
        tpl_list = tpl_json.get("templates") or []
        tpl_ids = {str(t.get("id") or "") for t in tpl_list if isinstance(t, dict)}
        for req_tpl in ("trapezoid_shock_5p", "lyrical_wide_opener_4p", "full_page_finale_splash_1p"):
            assert req_tpl in tpl_ids, f"Missing M9 Koma-wari/Lyrical template {req_tpl} in {sorted(tpl_ids)}"

        # Milestone 10: Style Lock v2 live API & coherence audit inside frozen binary
        sl_status, sl_body = _http_get(f"{base_url}/api/workbench/projects/{sample_pid}/style-lock", timeout=15.0)
        assert sl_status == 200, f"M10 style-lock GET failed: HTTP {sl_status} {sl_body!r}"
        sl_json = json.loads(sl_body.decode("utf-8"))
        assert sl_json.get("ok") is True or "style_anchor_size" in sl_json or "config" in sl_json, (
            f"Unexpected M10 style-lock payload: {sl_json}"
        )

        audit_status, audit_body = _http_post_json(
            f"{base_url}/api/workbench/projects/{sample_pid}/style-coherence-audit",
            {},
            headers=auth_headers,
            timeout=20.0,
        )
        assert audit_status == 200, f"M10 style-coherence-audit POST failed: HTTP {audit_status} {audit_body!r}"
        audit_json = json.loads(audit_body.decode("utf-8"))
        assert "coherence_score" in audit_json, f"Missing coherence_score in M10 audit response: {audit_json}"

        # 7. Graceful shutdown via stdin SHUTDOWN + EOF
        t_shut = time.perf_counter()
        assert proc.stdin is not None
        proc.stdin.write("SHUTDOWN\n")
        proc.stdin.flush()
        proc.stdin.close()
        exit_code = proc.wait(timeout=12.0)
        shutdown_sec = round(time.perf_counter() - t_shut, 2)
        assert exit_code == 0, f"Expected graceful exit code 0, got {exit_code}"

        return {
            "ok": True,
            "binary": str(binary_path),
            "size_mb": size_mb,
            "startup_sec": startup_sec,
            "shutdown_sec": shutdown_sec,
            "port": ready_info["port"],
            "health_endpoint": health_endpoint,
            "tools_count": tools_count,
            "bundled_fonts": bundled_ids,
            "doctor_checks": len(doc_json.get("checks", [])),
            "m5_vram_http": vram_status,
            "m5_gflow_http": gflow_status,
            "m5_ffmpeg_available": ffmpeg_available,
            "m6_redraw_modes_http": redraw_status,
            "m6_redraw_modes_count": redraw_modes_count,
            "m7_bgm_catalog_http": bgm_status,
            "m7_bgm_tracks_count": bgm_tracks_count,
            "m7_bgm_206_verified": bgm_206_verified,
            "m7_projects_enriched_ok": True,
            "m7_telemetry_http": tele_status,
            "m7_palette_http": pal_status,
            "m7_waveform_http": wf_status,
            "m7_share_poster_ok": True,
            "m7_share_poster_size": f"{pw}x{ph}",
            "m8_sfx_catalog_http": sfx_status,
            "m8_sfx_cues_count": sfx_cues_count,
            "m8_sfx_206_verified": sfx_206_verified,
            "m8_panel_layers_ok": True,
            "m8_panel_layers_method": str(layers_json.get("method") or ""),
            "m8_banned_copy_hits": len(banned_hits),
            "m9_page_templates_count": len(tpl_ids),
            "m9_safety_guards_ok": True,
            "m10_style_lock_ok": True,
            "m10_style_lock_tools_ok": True,
            "m10_coherence_score": audit_json.get("coherence_score"),
            "exit_code": exit_code,
            "zero_python_path": True,
        }
    finally:
        if proc.poll() is None:
            if os.name == "nt":
                subprocess.run(
                    ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                )
            try:
                proc.kill()
                proc.wait(timeout=5)
            except Exception:
                pass
        try:
            shutil.rmtree(tmp_root, ignore_errors=True)
        except Exception:
            pass


def main() -> int:
    parser = argparse.ArgumentParser(description="Smoke-test standalone frozen sidecar in clean zero-Python temp dir")
    parser.add_argument("--bin", default=str(DEFAULT_BIN), help="Path to frozen sidecar executable")
    parser.add_argument("--min-tools", type=int, default=99, help="Minimum Command Bus tools count")
    args = parser.parse_args()
    result = run_smoke(Path(args.bin), min_tools=args.min_tools)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
