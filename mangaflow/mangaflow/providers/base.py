"""Base abstractions and shared image/reference helpers for all MangaFlow providers."""

from __future__ import annotations

import base64
import io
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image


# Supported aspect ratios across Nano Banana models (mirrors manga-editor-desu google-image-provider.js)
NANO_BANANA_ASPECT_RATIOS: list[tuple[str, float]] = [
    ("21:9", 21 / 9),
    ("16:9", 16 / 9),
    ("3:2", 3 / 2),
    ("4:3", 4 / 3),
    ("5:4", 5 / 4),
    ("1:1", 1.0),
    ("4:5", 4 / 5),
    ("3:4", 3 / 4),
    ("2:3", 2 / 3),
    ("9:16", 9 / 16),
]

# SDXL / Anima safe training buckets (mirrors manga-editor-desu panel-composition.js)
SDXL_BUCKETS: list[tuple[int, int]] = [
    (640, 1536),
    (768, 1344),
    (832, 1216),
    (896, 1152),
    (1024, 1024),
    (1152, 896),
    (1216, 832),
    (1344, 768),
    (1536, 640),
]


# Exact canonical SDXL/Anima bucket (multiples of 64) matched 1:1 to every Nano Banana aspect ratio
ASPECT_RATIO_TO_BUCKET: dict[str, tuple[int, int]] = {
    "21:9": (1536, 640),
    "16:9": (1344, 768),
    "3:2": (1216, 832),
    "4:3": (1152, 896),
    "5:4": (1152, 896),
    "1:1": (1024, 1024),
    "4:5": (896, 1152),
    "3:4": (896, 1152),
    "2:3": (832, 1216),
    "9:16": (768, 1344),
}


def pick_aspect_ratio(width: int, height: int, candidates: list[tuple[str, float]] | None = None) -> str:
    """Pick closest aspect ratio in log space (symmetric for portrait and landscape)."""
    if width <= 0 or height <= 0:
        return "1:1"
    target = width / height
    pool = candidates or NANO_BANANA_ASPECT_RATIOS
    best_label, _ = min(pool, key=lambda item: abs(math.log(item[1] / target)))
    return best_label


def pick_sdxl_bucket(width: int, height: int) -> tuple[int, int]:
    """Pick SDXL/Anima bucket resolution (multiples of 64) strictly synchronized with `pick_aspect_ratio`."""
    if width <= 0 or height <= 0:
        return (1024, 1024)
    ratio = width / height
    if ratio < 0.47:
        return (640, 1536)
    ar = pick_aspect_ratio(width, height)
    if ar in ASPECT_RATIO_TO_BUCKET:
        return ASPECT_RATIO_TO_BUCKET[ar]
    target = math.log(ratio)
    return min(SDXL_BUCKETS, key=lambda wh: abs(math.log(wh[0] / wh[1]) - target))


def encode_image_file(path: str | Path, max_edge: int = 1024, fmt: str = "PNG") -> tuple[str, str, int, int]:
    """Load an image, cap its longest edge to save tokens/payload, and return (base64_str, mime_type, w, h)."""
    img = Image.open(path)
    if img.mode not in ("RGB", "RGBA"):
        img = img.convert("RGB")
    w, h = img.size
    if max(w, h) > max_edge:
        scale = max_edge / max(w, h)
        w = max(1, int(round(w * scale)))
        h = max(1, int(round(h * scale)))
        img = img.resize((w, h), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    out_fmt = fmt.upper()
    if out_fmt == "JPEG" and img.mode == "RGBA":
        img = img.convert("RGB")
    save_kwargs: dict[str, Any] = {"quality": 92} if out_fmt in ("JPEG", "WEBP") else {}
    img.save(buf, format=out_fmt, **save_kwargs)
    mime = f"image/{'jpeg' if out_fmt == 'JPEG' else out_fmt.lower()}"
    return base64.b64encode(buf.getvalue()).decode("ascii"), mime, w, h


def file_to_data_url(path: str | Path, max_edge: int = 1024, fmt: str = "WEBP") -> tuple[str, str, int, int, int]:
    """Encode image to data URL plus metadata (data_url, mime_type, w, h, raw_bytes)."""
    b64, mime, w, h = encode_image_file(path, max_edge=max_edge, fmt=fmt)
    raw_bytes = len(base64.b64decode(b64))
    return f"data:{mime};base64,{b64}", mime, w, h, raw_bytes


@dataclass
class ReferenceAttachment:
    """Single reference image attached to a generation request."""

    id: str
    path: str
    role: str  # "character" | "background" | "prop" | "source" | "prev_panel" | "style" | "other"
    name: str
    note: str = ""


@dataclass
class ImageGenRequest:
    """Normalized image generation / redraw request across all backends."""

    panel_id: str
    prompt_natural: str
    prompt_danbooru: str = ""
    negative_prompt: str = ""
    width: int = 1024
    height: int = 1024
    aspect_ratio: str = ""
    seed: int = 0
    references: list[ReferenceAttachment] = field(default_factory=list)
    reference_groups: list[dict[str, Any]] = field(default_factory=list)
    source_image_path: str | None = None  # For I2I / Manga2Manga redraw
    denoise: float = 0.65
    loras: list[dict[str, Any]] = field(default_factory=list)
    output_path: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def resolved_aspect_ratio(self) -> str:
        return self.aspect_ratio or pick_aspect_ratio(self.width, self.height)


@dataclass
class ImageGenResult:
    """Result returned by any ImageProvider."""

    output_path: str
    provider: str
    model: str
    seed: int = 0
    width: int = 0
    height: int = 0
    notes: str = ""


class ImageProvider(ABC):
    """Unified interface implemented by Nano Banana, ComfyUI, and OpenAI-compatible image providers."""

    name: str = "base"

    @property
    def supports_multi_reference(self) -> bool:
        return False

    @property
    def prefers_danbooru_tags(self) -> bool:
        return False

    @abstractmethod
    async def generate(self, request: ImageGenRequest) -> ImageGenResult:
        """Execute T2I, reference-anchored generation, or I2I redraw and save image to request.output_path."""

    @abstractmethod
    async def health_check(self) -> dict[str, Any]:
        """Verify reachability and authentication without billing an image generation."""

    async def prepare_batch(self) -> None:
        """Optional hook called before a batch of image generations (e.g., VRAM unload)."""

    async def finish_batch(self) -> None:
        """Optional hook called after a batch finishes (e.g., VRAM reload / cache free)."""


class LLMProvider(ABC):
    """Unified interface for text and multimodal (vision) LLM calls."""

    name: str = "base_llm"

    @abstractmethod
    async def chat_text(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        json_mode: bool = False,
        temperature: float | None = None,
    ) -> str:
        """Text completion."""

    @abstractmethod
    async def chat_vision(
        self,
        system_prompt: str,
        user_prompt: str,
        image_paths: list[str | Path],
        *,
        json_mode: bool = False,
        temperature: float | None = None,
    ) -> str:
        """Multimodal vision completion with one or more image paths."""

    @abstractmethod
    async def health_check(self) -> dict[str, Any]:
        """Check LLM connectivity and auth."""
