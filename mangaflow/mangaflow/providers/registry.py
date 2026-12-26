"""Provider factory & environment health diagnostics."""

from __future__ import annotations

from typing import Any

from ..core.config import MangaFlowConfig
from .base import ImageProvider, LLMProvider
from .comfyui import ComfyUIProvider
from .llm import UnifiedLLMProvider
from .nano_banana import NanoBananaProvider
from .openai_compat import OpenAICompatImageProvider


def create_image_provider(config: MangaFlowConfig, override_name: str | None = None) -> ImageProvider:
    name = override_name or config.active_image_provider
    if name == "nano_banana":
        return NanoBananaProvider(config.nano_banana)
    if name == "comfyui":
        return ComfyUIProvider(config.comfyui)
    if name == "openai_compat":
        return OpenAICompatImageProvider(config.openai_image)
    raise ValueError(f"Unknown image provider: {name}")


def create_llm_provider(config: MangaFlowConfig) -> LLMProvider:
    return UnifiedLLMProvider(config.llm)


async def run_doctor(config: MangaFlowConfig) -> dict[str, Any]:
    """Run non-destructive health checks across active image, fallback image, and LLM providers."""
    primary = create_image_provider(config)
    llm = create_llm_provider(config)
    report: dict[str, Any] = {
        "active_image_provider": await primary.health_check(),
        "llm_provider": await llm.health_check(),
    }
    if config.fallback_image_provider != "none":
        fb = create_image_provider(config, override_name=config.fallback_image_provider)
        report["fallback_image_provider"] = await fb.health_check()
    return report
