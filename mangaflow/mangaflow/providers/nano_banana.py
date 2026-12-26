"""Google Nano Banana Image Provider (Priority #1).

Supports four deployment & authentication modes:
1. `interactions`: Gemini Interactions API (`POST /v1beta/interactions`), matching `manga-editor-desu/js/ai/provider/google-image-provider.js`
   with up to 14 inline reference images, numbered `Image N:` role preambles, and relationship groups.
2. `generate_content`: Gemini REST `generateContent` (`POST /v1beta/models/{model}:generateContent`)
   with `responseModalities: ["IMAGE"]` + `imageConfig`. Works with both API Key (`x-goog-api-key`)
   AND Google Cloud / Workspace OAuth Bearer subscription tokens (`gcloud_adc` / `bearer_token`).
3. `openai_compat`: Third-party subscription proxy / gateway exposing OpenAI-compatible image or chat endpoints.
4. `external_hook`: External CLI / Agent Subprocess Hook (e.g. Antigravity / custom subscription runner)
   that reads a JSON request manifest and writes the output image.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import random
import shlex
import tempfile
import time
from pathlib import Path
from typing import Any

import aiohttp
from PIL import Image

from ..core.config import NanoBananaConfig, clear_gcloud_token_cache
from .base import (
    ImageGenRequest,
    ImageGenResult,
    ImageProvider,
    ReferenceAttachment,
    encode_image_file,
)


ROLE_LABELS: dict[str, str] = {
    "source": "original manga panel composition and pose reference to redraw/restyle",
    "prev_panel": "previous panel of the same page for visual and lighting continuity",
    "character": "character design reference sheet (preserve face, hair, signature anchor, and outfit)",
    "background": "location and environment reference sheet (preserve architecture, lighting, and atmosphere)",
    "prop": "prop / object reference",
    "style": "art style and rendering finish reference",
    "style_anchor": "established style and palette anchor panel from this episode (match exact rendering finish, linework/lighting, and color grading)",
    "other": "visual reference",
}

MODEL_REF_CAPS: dict[str, dict[str, int] | None] = {
    "gemini-3.1-flash-lite-image": {"object": 14, "character": 0, "style": 0},
    "gemini-3.1-flash-image": {"object": 10, "character": 4, "style": 0},
    "gemini-3-pro-image": {"object": 6, "character": 5, "style": 3},
    "gemini-2.5-flash-image": None,
}


def build_reference_preamble(
    attachments: list[ReferenceAttachment],
    groups: list[dict[str, Any]] | None = None,
) -> str:
    """Build deterministic Image 1..N role descriptions matching exact attachment order."""
    if not attachments:
        return ""
    lines: list[str] = []
    idx_by_id: dict[str, int] = {}
    name_by_id: dict[str, str] = {}
    for idx, att in enumerate(attachments, start=1):
        idx_by_id[att.id] = idx
        name_by_id[att.id] = att.name or att.role
        label = ROLE_LABELS.get(att.role, ROLE_LABELS["other"])
        detail = f" - {att.name}" if att.name else ""
        note = f" ({att.note})" if att.note else ""
        lines.append(f"Image {idx}: {label}{detail}{note}")

    for grp in groups or []:
        ids = [rid for rid in grp.get("ids", []) if rid in idx_by_id]
        if len(ids) < 2:
            continue
        anchor_id = ids[0]
        others = ", ".join(f"Image {idx_by_id[rid]} ({name_by_id[rid]})" for rid in ids[1:])
        gprompt = str(grp.get("prompt", "")).strip()
        suffix = f": {gprompt}" if gprompt else ""
        lines.append(
            f"Relationship: {others} is paired with Image {idx_by_id[anchor_id]} ({name_by_id[anchor_id]}){suffix}"
        )
    return "\n".join(lines)


class NanoBananaProvider(ImageProvider):
    """Universal Google Nano Banana image generation & multi-reference consistency provider."""

    name = "nano_banana"

    def __init__(self, config: NanoBananaConfig) -> None:
        self.cfg = config
        self._pace_lock: asyncio.Lock | None = None
        self._last_req_ts: float = 0.0

    async def _pace_request(self) -> None:
        interval = float(getattr(self.cfg, "min_request_interval_seconds", 0.0) or 0.0)
        if interval <= 0:
            return
        if self._pace_lock is None:
            self._pace_lock = asyncio.Lock()
        async with self._pace_lock:
            now = time.monotonic()
            wait = self._last_req_ts + interval - now
            if wait > 0:
                await asyncio.sleep(wait)
            self._last_req_ts = time.monotonic()

    @property
    def supports_multi_reference(self) -> bool:
        return True

    @property
    def prefers_danbooru_tags(self) -> bool:
        return False

    def _auth_headers(self) -> dict[str, str]:
        headers: dict[str, str] = {"Content-Type": "application/json"}
        secret = self.cfg.auth.resolve_secret()
        if not secret:
            if self.cfg.protocol != "external_hook" and self.cfg.auth.mode != "none":
                raise RuntimeError(
                    "Nano Banana auth credentials missing. Configure api_key/GEMINI_API_KEY, "
                    "bearer_token, gcloud_adc subscription auth, or protocol='external_hook'."
                )
            return headers

        if self.cfg.auth.mode in ("bearer_token", "gcloud_adc"):
            headers["Authorization"] = f"Bearer {secret}"
            proj = self.cfg.billing_project or (
                self.cfg.resolved_vertex_project() if self.cfg.protocol == "vertex_ai" else ""
            )
            if proj:
                headers["X-Goog-User-Project"] = proj
        elif self.cfg.auth.mode == "api_key":
            header_name = self.cfg.auth.header_name or (
                "Authorization" if self.cfg.protocol == "openai_compat" else "x-goog-api-key"
            )
            headers[header_name] = f"Bearer {secret}" if header_name.lower() == "authorization" else secret
        return headers

    def _vertex_generate_url(self) -> str:
        project = self.cfg.resolved_vertex_project()
        if not project:
            raise RuntimeError(
                "Vertex AI protocol requires `vertex_project` (or an active `gcloud config get-value project`)."
            )
        loc = self.cfg.vertex_location or "global"
        host = "aiplatform.googleapis.com" if loc == "global" else f"{loc}-aiplatform.googleapis.com"
        return f"https://{host}/v1/projects/{project}/locations/{loc}/publishers/google/models/{self.cfg.model}:generateContent"

    def _collect_attachments(self, request: ImageGenRequest) -> list[ReferenceAttachment]:
        attachments: list[ReferenceAttachment] = []
        seen_paths: set[str] = set()
        if request.source_image_path and Path(request.source_image_path).is_file():
            src_note = str((request.metadata or {}).get("source_ref_note") or "").strip() or (
                "preserve panel composition, camera angle, and character poses while redrawing in target style with zero baked-in text"
            )
            attachments.append(
                ReferenceAttachment(
                    id="__source__",
                    path=request.source_image_path,
                    role="source",
                    name="source panel",
                    note=src_note,
                )
            )
            seen_paths.add(str(Path(request.source_image_path).resolve()))

        for ref in request.references:
            if not ref.path or not Path(ref.path).is_file():
                continue
            rpath = str(Path(ref.path).resolve())
            if rpath in seen_paths:
                continue
            attachments.append(ref)
            seen_paths.add(rpath)
            if len(attachments) >= self.cfg.max_references:
                break
        return attachments

    def _compose_full_prompt(self, request: ImageGenRequest, attachments: list[ReferenceAttachment]) -> str:
        base_prompt = request.prompt_natural.strip() or request.prompt_danbooru.strip()
        if not attachments or not self.cfg.describe_references_in_prompt:
            return base_prompt
        preamble = build_reference_preamble(attachments, request.reference_groups)
        return f"{preamble}\n\n{base_prompt}"

    def _save_image_bytes(self, raw_bytes: bytes, output_path: str) -> tuple[int, int]:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        img = Image.open(io.BytesIO(raw_bytes))
        w, h = img.size
        suffix = out.suffix.lower()
        if suffix in (".jpg", ".jpeg"):
            if img.mode == "RGBA":
                img = img.convert("RGB")
            img.save(out, format="JPEG", quality=95)
        elif suffix == ".webp":
            img.save(out, format="WEBP", quality=95)
        else:
            img.save(out, format="PNG")
        return w, h

    async def generate(self, request: ImageGenRequest) -> ImageGenResult:
        attachments = self._collect_attachments(request)
        full_prompt = self._compose_full_prompt(request, attachments)
        aspect_ratio = request.resolved_aspect_ratio()

        if self.cfg.protocol == "external_hook":
            return await self._generate_external_hook(request, full_prompt, aspect_ratio, attachments)
        if self.cfg.protocol == "interactions":
            return await self._generate_interactions(request, full_prompt, aspect_ratio, attachments)
        if self.cfg.protocol in ("generate_content", "vertex_ai"):
            return await self._generate_content(request, full_prompt, aspect_ratio, attachments)
        if self.cfg.protocol == "openai_compat":
            return await self._generate_openai_compat(request, full_prompt, aspect_ratio, attachments)
        raise ValueError(f"Unsupported Nano Banana protocol: {self.cfg.protocol}")

    async def _generate_interactions(
        self,
        request: ImageGenRequest,
        full_prompt: str,
        aspect_ratio: str,
        attachments: list[ReferenceAttachment],
    ) -> ImageGenResult:
        input_blocks: list[dict[str, Any]] = [{"type": "text", "text": full_prompt}]
        for att in attachments:
            b64, mime, _, _ = encode_image_file(att.path, max_edge=1024, fmt="WEBP")
            input_blocks.append({"type": "image", "data": b64, "mime_type": mime})

        response_format: dict[str, Any] = {"type": "image", "aspect_ratio": aspect_ratio}
        if self.cfg.image_size and not (
            self.cfg.model == "gemini-3.1-flash-lite-image" and self.cfg.image_size != "1K"
        ):
            response_format["image_size"] = self.cfg.image_size

        payload: dict[str, Any] = {
            "model": self.cfg.model,
            "input": input_blocks,
            "response_format": response_format,
        }
        url = self.cfg.base_url.rstrip("/") + "/interactions"
        timeout = aiohttp.ClientTimeout(total=self.cfg.timeout_seconds)
        async with aiohttp.ClientSession(timeout=timeout, trust_env=True) as session:
            async with session.post(url, headers=self._auth_headers(), json=payload) as resp:
                body_text = await resp.text()
                if resp.status >= 400:
                    raise RuntimeError(f"Nano Banana Interactions HTTP {resp.status}: {body_text[:400]}")
                data = json.loads(body_text)

        # Inspect only final model_output steps (mirrors google-image-provider.js)
        image_block: dict[str, Any] | None = None
        refusal_texts: list[str] = []
        for step in data.get("steps", []) or []:
            if step.get("type") != "model_output":
                continue
            for item in step.get("content", []) or []:
                if item.get("type") == "image" and item.get("data"):
                    image_block = item
                elif item.get("type") == "text" and item.get("text"):
                    refusal_texts.append(item["text"])

        # Fallback: some gateway variants return top-level `outputs`
        if not image_block:
            for item in data.get("outputs", []) or []:
                if item.get("type") == "image" and item.get("data"):
                    image_block = item
                elif item.get("type") == "text" and item.get("text"):
                    refusal_texts.append(item["text"])

        if not image_block:
            reason = " ".join(refusal_texts).strip() or "No image block returned"
            raise RuntimeError(f"Nano Banana returned no image: {reason[:300]}")

        raw = base64.b64decode(image_block["data"])
        w, h = self._save_image_bytes(raw, request.output_path)
        return ImageGenResult(
            output_path=request.output_path,
            provider=self.name,
            model=self.cfg.model,
            seed=request.seed,
            width=w,
            height=h,
        )

    async def _generate_content(
        self,
        request: ImageGenRequest,
        full_prompt: str,
        aspect_ratio: str,
        attachments: list[ReferenceAttachment],
    ) -> ImageGenResult:
        parts: list[dict[str, Any]] = [{"text": full_prompt}]
        for att in attachments:
            b64, mime, _, _ = encode_image_file(att.path, max_edge=1024, fmt="PNG")
            parts.append({"inlineData": {"mimeType": mime, "data": b64}})

        image_cfg: dict[str, Any] = {"aspectRatio": aspect_ratio}
        if self.cfg.image_size and "2.5" not in self.cfg.model and not (
            self.cfg.model == "gemini-3.1-flash-lite-image" and self.cfg.image_size != "1K"
        ):
            image_cfg["imageSize"] = self.cfg.image_size

        payload: dict[str, Any] = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "responseModalities": ["TEXT", "IMAGE"],
                "imageConfig": image_cfg,
            },
        }
        url = (
            self._vertex_generate_url()
            if self.cfg.protocol == "vertex_ai"
            else f"{self.cfg.base_url.rstrip('/')}/models/{self.cfg.model}:generateContent"
        )
        timeout = aiohttp.ClientTimeout(total=self.cfg.timeout_seconds)
        data: dict[str, Any] | None = None
        last_err = ""

        async with aiohttp.ClientSession(timeout=timeout, trust_env=True) as session:
            for attempt in range(6):
                await self._pace_request()
                try:
                    async with session.post(url, headers=self._auth_headers(), json=payload) as resp:
                        body_text = await resp.text()
                        if resp.status == 401 and self.cfg.auth.mode == "gcloud_adc" and attempt == 0:
                            clear_gcloud_token_cache()
                            continue
                        if resp.status == 400 and "imageSize" in body_text and "imageSize" in image_cfg:
                            image_cfg.pop("imageSize", None)
                            continue
                        if resp.status == 429 and attempt < 5:
                            last_err = f"HTTP 429: {body_text[:280]}"
                            delay = min(65.0, 8.0 * (1.8**attempt)) + random.uniform(0.5, 2.5)
                            await asyncio.sleep(delay)
                            continue
                        if resp.status in (500, 502, 503, 504) and attempt < 5:
                            last_err = f"HTTP {resp.status}: {body_text[:280]}"
                            delay = min(45.0, 3.5 * (2**attempt)) + random.uniform(0.5, 2.0)
                            await asyncio.sleep(delay)
                            continue
                        if resp.status >= 400:
                            raise RuntimeError(f"Nano Banana ({self.cfg.protocol}) HTTP {resp.status}: {body_text[:400]}")
                        data = json.loads(body_text)
                        break
                except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as exc:
                    last_err = f"{type(exc).__name__}: {exc}"
                    if attempt < 5:
                        await asyncio.sleep(3.0 * (attempt + 1))
                        continue
                    raise RuntimeError(f"Nano Banana ({self.cfg.protocol}) network error after retries: {last_err}") from exc

        if data is None:
            raise RuntimeError(f"Nano Banana ({self.cfg.protocol}) failed after retries: {last_err}")

        # Prefer final non-thought image part (Gemini 3 Pro Image may emit interim `thought: true` draft images)
        final_image_b64: str | None = None
        fallback_image_b64: str | None = None
        texts: list[str] = []
        for cand in data.get("candidates", []) or []:
            for part in (cand.get("content") or {}).get("parts", []) or []:
                is_thought = bool(part.get("thought"))
                inline = part.get("inlineData") or part.get("inline_data")
                if inline and inline.get("data"):
                    if is_thought:
                        fallback_image_b64 = inline["data"]
                    else:
                        final_image_b64 = inline["data"]
                elif part.get("text") and not is_thought:
                    texts.append(part["text"])

        image_b64 = final_image_b64 or fallback_image_b64
        if not image_b64:
            reason = " ".join(texts).strip() or json.dumps(data.get("promptFeedback", {}), ensure_ascii=False)
            finish_reasons = [c.get("finishReason") for c in (data.get("candidates") or []) if c.get("finishReason")]
            raise RuntimeError(
                f"Nano Banana ({self.cfg.protocol}) returned no image "
                f"(finishReason={finish_reasons}): {reason[:300]}"
            )

        w, h = self._save_image_bytes(base64.b64decode(image_b64), request.output_path)
        return ImageGenResult(
            output_path=request.output_path,
            provider=self.name,
            model=self.cfg.model,
            seed=request.seed,
            width=w,
            height=h,
        )

    async def _generate_openai_compat(
        self,
        request: ImageGenRequest,
        full_prompt: str,
        aspect_ratio: str,
        attachments: list[ReferenceAttachment],
    ) -> ImageGenResult:
        """Call subscription/proxy gateway exposing OpenAI chat/completions or images/generations."""
        content: list[dict[str, Any]] = [{"type": "text", "text": f"[aspect_ratio={aspect_ratio}]\n{full_prompt}"}]
        for att in attachments:
            b64, mime, _, _ = encode_image_file(att.path, max_edge=1024, fmt="PNG")
            content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})

        payload = {
            "model": self.cfg.model,
            "messages": [{"role": "user", "content": content}],
            "modalities": ["image", "text"],
        }
        url = self.cfg.base_url.rstrip("/") + "/chat/completions"
        timeout = aiohttp.ClientTimeout(total=self.cfg.timeout_seconds)
        async with aiohttp.ClientSession(timeout=timeout, trust_env=True) as session:
            async with session.post(url, headers=self._auth_headers(), json=payload) as resp:
                body_text = await resp.text()
                if resp.status >= 400:
                    raise RuntimeError(f"Nano Banana proxy HTTP {resp.status}: {body_text[:400]}")
                data = json.loads(body_text)

        msg = ((data.get("choices") or [{}])[0]).get("message") or {}
        # Handle common proxy conventions: message.images, content list with image_url, or base64 data URL in text
        img_b64: str | None = None
        for item in msg.get("images", []) or []:
            url_str = (item.get("image_url") or {}).get("url", "") or item.get("b64_json", "")
            if url_str.startswith("data:"):
                img_b64 = url_str.split(",", 1)[1]
            elif url_str:
                img_b64 = url_str
        if not img_b64 and isinstance(msg.get("content"), list):
            for part in msg["content"]:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    u = (part.get("image_url") or {}).get("url", "")
                    if u.startswith("data:"):
                        img_b64 = u.split(",", 1)[1]
        if not img_b64 and isinstance(msg.get("content"), str) and "base64," in msg["content"]:
            img_b64 = msg["content"].split("base64,", 1)[1].split(")", 1)[0].split('"', 1)[0].strip()

        if not img_b64:
            raise RuntimeError(f"OpenAI-compat Nano Banana proxy returned no image: {str(msg)[:300]}")

        w, h = self._save_image_bytes(base64.b64decode(img_b64), request.output_path)
        return ImageGenResult(
            output_path=request.output_path,
            provider=self.name,
            model=self.cfg.model,
            seed=request.seed,
            width=w,
            height=h,
        )

    async def _generate_external_hook(
        self,
        request: ImageGenRequest,
        full_prompt: str,
        aspect_ratio: str,
        attachments: list[ReferenceAttachment],
    ) -> ImageGenResult:
        """Bridge to an external subscription CLI or agent harness command.

        The hook command receives `{request_json}` and `{output_path}` placeholders (or request_json as last arg).
        """
        if not self.cfg.external_hook_cmd:
            raise RuntimeError("protocol='external_hook' requires nano_banana.external_hook_cmd")

        out_path = Path(request.output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        hook_payload = {
            "panel_id": request.panel_id,
            "model": self.cfg.model,
            "prompt": full_prompt,
            "aspect_ratio": aspect_ratio,
            "image_size": self.cfg.image_size,
            "width": request.width,
            "height": request.height,
            "seed": request.seed,
            "output_path": str(out_path.resolve()),
            "references": [
                {"id": a.id, "path": str(Path(a.path).resolve()), "role": a.role, "name": a.name, "note": a.note}
                for a in attachments
            ],
        }
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
            json.dump(hook_payload, tf, ensure_ascii=False, indent=2)
            req_json_path = tf.name

        try:
            cmd_str = self.cfg.external_hook_cmd
            if "{request_json}" in cmd_str or "{output_path}" in cmd_str:
                cmd_str = cmd_str.format(request_json=req_json_path, output_path=str(out_path.resolve()))
            else:
                cmd_str = f"{cmd_str} {shlex.quote(req_json_path)}"

            proc = await asyncio.create_subprocess_shell(
                cmd_str,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=self.cfg.timeout_seconds)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"External Nano Banana hook failed (exit {proc.returncode}): "
                    f"{stderr.decode('utf-8', errors='replace')[:400]}"
                )
            if not out_path.is_file():
                raise RuntimeError(
                    f"External hook exited 0 but did not produce {out_path}. "
                    f"stdout={stdout.decode('utf-8', errors='replace')[:200]}"
                )
            img = Image.open(out_path)
            w, h = img.size
            return ImageGenResult(
                output_path=str(out_path),
                provider=self.name,
                model=self.cfg.model,
                seed=request.seed,
                width=w,
                height=h,
            )
        finally:
            Path(req_json_path).unlink(missing_ok=True)

    async def health_check(self) -> dict[str, Any]:
        if self.cfg.protocol == "external_hook":
            return {
                "provider": self.name,
                "protocol": "external_hook",
                "ok": bool(self.cfg.external_hook_cmd),
                "model": self.cfg.model,
                "reference_support": MODEL_REF_CAPS.get(self.cfg.model),
            }
        try:
            headers = self._auth_headers()
            timeout = aiohttp.ClientTimeout(total=20)
            async with aiohttp.ClientSession(timeout=timeout, trust_env=True) as session:
                if self.cfg.protocol == "vertex_ai":
                    url = self._vertex_generate_url()
                    body = {
                        "contents": [{"role": "user", "parts": [{"text": "ping"}]}],
                        "generationConfig": {"maxOutputTokens": 5},
                    }
                    async with session.post(url, headers=headers, json=body) as resp:
                        ok = resp.status < 400
                        detail = f"ready (vertex_project={self.cfg.resolved_vertex_project()}, loc={self.cfg.vertex_location})" if ok else (await resp.text())[:200]
                else:
                    url = (
                        f"{self.cfg.base_url.rstrip('/')}/models?pageSize=1"
                        if self.cfg.protocol in ("interactions", "generate_content")
                        else f"{self.cfg.base_url.rstrip('/')}/models"
                    )
                    async with session.get(url, headers=headers) as resp:
                        ok = resp.status < 400
                        detail = "ready" if ok else (await resp.text())[:200]
            return {
                "provider": self.name,
                "protocol": self.cfg.protocol,
                "auth_mode": self.cfg.auth.mode,
                "model": self.cfg.model,
                "ok": ok,
                "detail": detail,
                "reference_support": MODEL_REF_CAPS.get(self.cfg.model),
            }
        except Exception as exc:
            return {
                "provider": self.name,
                "protocol": self.cfg.protocol,
                "auth_mode": self.cfg.auth.mode,
                "model": self.cfg.model,
                "ok": False,
                "detail": str(exc),
            }
