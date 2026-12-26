"""Unified Multimodal LLM & VLM Provider.

Supports:
- Google Gemini REST API (API Key OR OAuth/gcloud ADC subscription auth)
- OpenAI-compatible APIs (Xinference Qwen3.8 with thinking disabled, Ollama, Grok, DeepSeek, OpenAI/Claude gateways)
- Subscription CLI wrappers (`codex exec` / `gemini` CLI) for zero-API-key subscription workflows
"""

from __future__ import annotations

import asyncio
import json
import re
import shlex
import shutil
import tempfile
from pathlib import Path
from typing import Any

import aiohttp

from ..core.config import LLMConfig, clear_gcloud_token_cache
from .base import LLMProvider, encode_image_file


def extract_json_object(raw: str) -> dict[str, Any]:
    """Robustly parse a JSON object from an LLM response (stripping markdown fences and stray prose)."""
    text = raw.strip()
    text = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", text)
    text = re.sub(r"\s*```$", "", text).strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        parsed = json.loads(match.group(0))
        if isinstance(parsed, dict):
            return parsed
    raise ValueError(f"LLM response did not contain a valid JSON object: {raw[:300]}")


class UnifiedLLMProvider(LLMProvider):
    """Single multimodal LLM client spanning Gemini, OpenAI-compatible, Xinference, Ollama, and CLI auth."""

    def __init__(self, config: LLMConfig) -> None:
        self.cfg = config
        self.name = config.provider

    def _headers(self) -> dict[str, str]:
        headers: dict[str, str] = {"Content-Type": "application/json"}
        secret = self.cfg.auth.resolve_secret()
        if not secret:
            return headers
        if self.cfg.provider == "gemini" and self.cfg.auth.mode == "api_key":
            headers[self.cfg.auth.header_name or "x-goog-api-key"] = secret
        else:
            headers["Authorization"] = f"Bearer {secret}"
            if self.cfg.provider in ("gemini", "vertex_ai") and self.cfg.auth.mode in ("bearer_token", "gcloud_adc"):
                proj = self.cfg.billing_project or (
                    self.cfg.resolved_vertex_project() if self.cfg.provider == "vertex_ai" else ""
                )
                if proj:
                    headers["X-Goog-User-Project"] = proj
        return headers

    def _gemini_url(self, model: str) -> str:
        if self.cfg.provider == "vertex_ai":
            project = self.cfg.resolved_vertex_project()
            if not project:
                raise RuntimeError("Vertex AI LLM requires `vertex_project` or active `gcloud` project.")
            loc = self.cfg.vertex_location or "global"
            host = "aiplatform.googleapis.com" if loc == "global" else f"{loc}-aiplatform.googleapis.com"
            return f"https://{host}/v1/projects/{project}/locations/{loc}/publishers/google/models/{model}:generateContent"
        return f"{self.cfg.base_url.rstrip('/')}/models/{model}:generateContent"

    async def chat_text(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        json_mode: bool = False,
        temperature: float | None = None,
    ) -> str:
        temp = self.cfg.temperature if temperature is None else temperature
        if self.cfg.provider in ("gemini", "vertex_ai"):
            return await self._gemini_chat(system_prompt, user_prompt, [], json_mode=json_mode, temperature=temp)
        if self.cfg.provider in ("cli_codex", "cli_gemini"):
            return await self._cli_chat(system_prompt, user_prompt, [])
        return await self._openai_chat(system_prompt, user_prompt, [], json_mode=json_mode, temperature=temp)

    async def chat_vision(
        self,
        system_prompt: str,
        user_prompt: str,
        image_paths: list[str | Path],
        *,
        json_mode: bool = False,
        temperature: float | None = None,
    ) -> str:
        temp = self.cfg.temperature if temperature is None else temperature
        if self.cfg.provider in ("gemini", "vertex_ai"):
            return await self._gemini_chat(system_prompt, user_prompt, image_paths, json_mode=json_mode, temperature=temp)
        if self.cfg.provider in ("cli_codex", "cli_gemini"):
            return await self._cli_chat(system_prompt, user_prompt, image_paths)
        return await self._openai_chat(system_prompt, user_prompt, image_paths, json_mode=json_mode, temperature=temp)

    async def _gemini_chat(
        self,
        system_prompt: str,
        user_prompt: str,
        image_paths: list[str | Path],
        *,
        json_mode: bool,
        temperature: float,
    ) -> str:
        model = self.cfg.vision_model if image_paths else self.cfg.text_model
        parts: list[dict[str, Any]] = [{"text": user_prompt}]
        for p in image_paths:
            b64, mime, _, _ = encode_image_file(p, max_edge=1024, fmt="JPEG")
            parts.append({"inlineData": {"mimeType": mime, "data": b64}})

        gen_cfg: dict[str, Any] = {"temperature": temperature, "maxOutputTokens": self.cfg.max_tokens}
        if json_mode:
            gen_cfg["responseMimeType"] = "application/json"

        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": gen_cfg,
        }
        url = self._gemini_url(model)
        data: dict[str, Any] | None = None
        txt = ""
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=self.cfg.timeout_seconds), trust_env=True) as session:
            for attempt in range(5):
                try:
                    async with session.post(url, headers=self._headers(), json=payload) as resp:
                        txt = await resp.text()
                        if resp.status == 401 and self.cfg.auth.mode == "gcloud_adc" and attempt == 0:
                            clear_gcloud_token_cache()
                            continue
                        if resp.status in (429, 500, 502, 503, 504) and attempt < 4:
                            await asyncio.sleep(2.0 * (2**attempt))
                            continue
                        if resp.status >= 400:
                            raise RuntimeError(f"Gemini ({self.cfg.provider}) LLM HTTP {resp.status}: {txt[:400]}")
                        data = json.loads(txt)
                        break
                except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as exc:
                    txt = f"{type(exc).__name__}: {exc}"
                    if attempt < 4:
                        await asyncio.sleep(2.0 * (attempt + 1))
                        continue
                    raise RuntimeError(f"Gemini ({self.cfg.provider}) LLM network error: {txt}") from exc
        if data is None:
            raise RuntimeError(f"Gemini ({self.cfg.provider}) LLM failed after retries: {txt[:300]}")
        # Skip `thought: true` reasoning parts emitted by Gemini 3.x thinking models
        chunks = [
            p["text"]
            for cand in (data.get("candidates") or [])
            for p in ((cand.get("content") or {}).get("parts") or [])
            if p.get("text") and not p.get("thought")
        ]
        if not chunks:
            raise RuntimeError(f"Gemini ({self.cfg.provider}) LLM returned empty text: {txt[:300]}")
        return "\n".join(chunks).strip()

    async def _openai_chat(
        self,
        system_prompt: str,
        user_prompt: str,
        image_paths: list[str | Path],
        *,
        json_mode: bool,
        temperature: float,
    ) -> str:
        model = self.cfg.vision_model if image_paths else self.cfg.text_model
        if image_paths:
            user_content: Any = [{"type": "text", "text": user_prompt}]
            for p in image_paths:
                b64, mime, _, _ = encode_image_file(p, max_edge=1024, fmt="JPEG")
                user_content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
        else:
            user_content = user_prompt

        payload: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "temperature": temperature,
            "max_tokens": self.cfg.max_tokens,
            "stream": False,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if self.cfg.provider == "xinference":
            payload["enable_thinking"] = False
            payload["chat_template_kwargs"] = {"enable_thinking": False}

        url = self.cfg.base_url.rstrip("/")
        if not url.endswith("/chat/completions"):
            url = url + "/chat/completions"

        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=self.cfg.timeout_seconds)) as session:
            async with session.post(url, headers=self._headers(), json=payload) as resp:
                txt = await resp.text()
                if resp.status >= 400:
                    raise RuntimeError(f"LLM ({self.cfg.provider}) HTTP {resp.status}: {txt[:400]}")
                data = json.loads(txt)
        content = (((data.get("choices") or [{}])[0]).get("message") or {}).get("content", "")
        if not content:
            raise RuntimeError(f"LLM returned empty content: {txt[:300]}")
        return str(content).strip()

    async def _cli_chat(
        self,
        system_prompt: str,
        user_prompt: str,
        image_paths: list[str | Path],
    ) -> str:
        """Delegate reasoning/QA to subscription-authenticated CLI (`codex exec` or `gemini`)."""
        default_bin = "codex" if self.cfg.provider == "cli_codex" else "gemini"
        binary = self.cfg.cli_binary or shutil.which(default_bin) or default_bin
        combined = f"{system_prompt}\n\n---\n\n{user_prompt}"

        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as out_tf:
            out_path = Path(out_tf.name)
        try:
            if self.cfg.provider == "cli_codex":
                args = [binary, "exec", "--skip-git-repo-check", "-o", str(out_path)]
                for img in image_paths:
                    args += ["-i", str(Path(img).resolve())]
                args.append(combined)
                proc = await asyncio.create_subprocess_exec(
                    *args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
                )
                stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=self.cfg.timeout_seconds)
                if out_path.is_file() and out_path.read_text(encoding="utf-8").strip():
                    return out_path.read_text(encoding="utf-8").strip()
                if proc.returncode != 0:
                    raise RuntimeError(f"codex CLI failed: {stderr.decode('utf-8', errors='replace')[:300]}")
                return stdout.decode("utf-8", errors="replace").strip()
            else:
                # gemini CLI non-interactive prompt
                args = [binary, "-p", combined]
                proc = await asyncio.create_subprocess_exec(
                    *args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
                )
                stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=self.cfg.timeout_seconds)
                if proc.returncode != 0:
                    raise RuntimeError(f"gemini CLI failed: {stderr.decode('utf-8', errors='replace')[:300]}")
                return stdout.decode("utf-8", errors="replace").strip()
        finally:
            out_path.unlink(missing_ok=True)

    async def health_check(self) -> dict[str, Any]:
        if self.cfg.provider in ("cli_codex", "cli_gemini"):
            binary = self.cfg.cli_binary or shutil.which("codex" if self.cfg.provider == "cli_codex" else "gemini")
            return {"provider": self.cfg.provider, "ok": bool(binary), "binary": binary or "not found"}
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=20), trust_env=True) as session:
                if self.cfg.provider == "vertex_ai":
                    url = self._gemini_url(self.cfg.text_model)
                    body = {
                        "contents": [{"role": "user", "parts": [{"text": "ping"}]}],
                        "generationConfig": {"maxOutputTokens": 5},
                    }
                    async with session.post(url, headers=self._headers(), json=body) as r:
                        ok = r.status < 400
                        detail = f"ready (vertex_project={self.cfg.resolved_vertex_project()})" if ok else f"HTTP {r.status}"
                else:
                    url = (
                        f"{self.cfg.base_url.rstrip('/')}/models?pageSize=1"
                        if self.cfg.provider == "gemini"
                        else f"{self.cfg.base_url.rstrip('/')}/models"
                    )
                    async with session.get(url, headers=self._headers()) as r:
                        ok = r.status < 400
                        detail = "ready" if ok else f"HTTP {r.status}"
            return {
                "provider": self.cfg.provider,
                "protocol": self.cfg.provider,
                "auth_mode": self.cfg.auth.mode,
                "model": self.cfg.text_model,
                "ok": ok,
                "detail": detail,
            }
        except Exception as exc:
            return {
                "provider": self.cfg.provider,
                "protocol": self.cfg.provider,
                "auth_mode": self.cfg.auth.mode,
                "model": self.cfg.text_model,
                "ok": False,
                "detail": str(exc),
            }
