"""Generic OpenAI-compatible Cloud Image Provider (OpenAI gpt-image-1 / Fal / Custom Bearer Proxies)."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any

import aiohttp
from PIL import Image

from ..core.config import OpenAIImageConfig
from .base import ImageGenRequest, ImageGenResult, ImageProvider


def _pick_openai_size(width: int, height: int) -> str:
    if width <= 0 or height <= 0:
        return "1024x1024"
    ratio = width / height
    if ratio > 1.2:
        return "1536x1024"
    if ratio < 0.83:
        return "1024x1536"
    return "1024x1024"


class OpenAICompatImageProvider(ImageProvider):
    """Cloud image provider supporting `/v1/images/generations` and `/v1/images/edits`."""

    name = "openai_compat"

    def __init__(self, config: OpenAIImageConfig) -> None:
        self.cfg = config

    @property
    def supports_multi_reference(self) -> bool:
        return True

    def _headers(self) -> dict[str, str]:
        secret = self.cfg.auth.resolve_secret()
        headers: dict[str, str] = {}
        if secret:
            headers["Authorization"] = f"Bearer {secret}"
        return headers

    async def generate(self, request: ImageGenRequest) -> ImageGenResult:
        prompt = request.prompt_natural.strip() or request.prompt_danbooru.strip()
        size = _pick_openai_size(request.width, request.height)
        base = self.cfg.base_url.rstrip("/")
        ref_files: list[Path] = []
        if request.source_image_path and Path(request.source_image_path).is_file():
            ref_files.append(Path(request.source_image_path))
        for ref in request.references:
            if ref.path and Path(ref.path).is_file():
                ref_files.append(Path(ref.path))

        timeout = aiohttp.ClientTimeout(total=self.cfg.timeout_seconds)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            if ref_files:
                form = aiohttp.FormData()
                form.add_field("model", self.cfg.model)
                form.add_field("prompt", prompt)
                form.add_field("size", size)
                form.add_field("quality", self.cfg.quality)
                for idx, rp in enumerate(ref_files[:6]):
                    form.add_field("image[]", rp.read_bytes(), filename=f"ref_{idx}_{rp.name}", content_type="image/png")
                async with session.post(f"{base}/images/edits", headers=self._headers(), data=form) as resp:
                    if resp.status >= 400:
                        raise RuntimeError(f"OpenAI image edit HTTP {resp.status}: {(await resp.text())[:400]}")
                    data = await resp.json()
            else:
                payload = {
                    "model": self.cfg.model,
                    "prompt": prompt,
                    "size": size,
                    "quality": self.cfg.quality,
                    "response_format": "b64_json",
                }
                async with session.post(
                    f"{base}/images/generations",
                    headers={**self._headers(), "Content-Type": "application/json"},
                    json=payload,
                ) as resp:
                    if resp.status >= 400:
                        raise RuntimeError(f"OpenAI image gen HTTP {resp.status}: {(await resp.text())[:400]}")
                    data = await resp.json()

            entry = (data.get("data") or [{}])[0]
            if entry.get("b64_json"):
                raw = base64.b64decode(entry["b64_json"])
            elif entry.get("url"):
                async with session.get(entry["url"]) as ir:
                    ir.raise_for_status()
                    raw = await ir.read()
            else:
                raise RuntimeError(f"No image returned from {base}: {str(data)[:300]}")

        out = Path(request.output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        img = Image.open(io.BytesIO(raw))
        img.save(out)
        return ImageGenResult(
            output_path=str(out),
            provider=self.name,
            model=self.cfg.model,
            seed=request.seed,
            width=img.width,
            height=img.height,
        )

    async def health_check(self) -> dict[str, Any]:
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=15)) as session:
                async with session.get(self.cfg.base_url.rstrip("/") + "/models", headers=self._headers()) as r:
                    ok = r.status < 400
                    detail = "ready" if ok else f"HTTP {r.status}"
            return {"provider": self.name, "protocol": "openai_compat", "auth_mode": self.cfg.auth.mode, "model": self.cfg.model, "ok": ok, "detail": detail}
        except Exception as exc:
            return {"provider": self.name, "protocol": "openai_compat", "auth_mode": self.cfg.auth.mode, "model": self.cfg.model, "ok": False, "detail": str(exc)}
