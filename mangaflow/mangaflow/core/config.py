"""Multi-backend authentication and runtime configuration for MangaFlow.

Supports:
- API Key authentication (Gemini / OpenAI / Fal / Grok / custom)
- Subscription / OAuth Bearer authentication (Google Cloud ADC / gcloud token / OAuth token / CLI wrappers like codex or gemini CLI)
- Local ComfyUI & Xinference / Ollama endpoints with 24G VRAM handoff controls
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

_GCLOUD_CACHE_LOCK = threading.Lock()
_GCLOUD_TOKEN_CACHE: tuple[str, float] | None = None
_GCLOUD_PROJECT_CACHE: str | None = None


def resolve_gcloud_project() -> str:
    """Resolve active Google Cloud project from env vars or `gcloud config get-value project`."""
    global _GCLOUD_PROJECT_CACHE
    for env_key in ("CLOUDSDK_CORE_PROJECT", "GOOGLE_CLOUD_PROJECT", "GCLOUD_PROJECT"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val
    with _GCLOUD_CACHE_LOCK:
        if _GCLOUD_PROJECT_CACHE:
            return _GCLOUD_PROJECT_CACHE
    gcloud = shutil.which("gcloud")
    if not gcloud:
        return ""
    try:
        proc = subprocess.run(
            [gcloud, "config", "get-value", "project", "--quiet"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        proj = proc.stdout.strip()
        if proc.returncode == 0 and proj and proj != "(unset)":
            with _GCLOUD_CACHE_LOCK:
                _GCLOUD_PROJECT_CACHE = proj
            return proj
    except Exception:
        pass
    return ""


def clear_gcloud_token_cache() -> None:
    """Force refresh of cached Google OAuth token (e.g. after HTTP 401)."""
    global _GCLOUD_TOKEN_CACHE
    with _GCLOUD_CACHE_LOCK:
        _GCLOUD_TOKEN_CACHE = None


class AuthConfig(BaseModel):
    """Unified authentication descriptor supporting API key, OAuth/subscription Bearer, gcloud ADC, or CLI wrapper."""

    mode: Literal["none", "api_key", "bearer_token", "gcloud_adc", "xinference_file", "cli_subscription"] = "api_key"
    api_key: str = ""
    api_key_env: str = ""
    bearer_token: str = ""
    bearer_token_env: str = ""
    header_name: str = ""  # Optional override (e.g. "x-goog-api-key" or "Authorization")
    credentials_file: str = ""
    cli_command: str = ""  # e.g. "codex" or "gemini" for subscription CLI auth

    def resolve_secret(self) -> str:
        """Resolve token or API key from config, environment, file, or gcloud ADC."""
        if self.mode == "none":
            return ""
        if self.mode == "api_key":
            if self.api_key:
                return self.api_key.strip()
            if self.api_key_env and os.environ.get(self.api_key_env):
                return os.environ[self.api_key_env].strip()
            return ""
        if self.mode == "bearer_token":
            if self.bearer_token:
                return self.bearer_token.strip()
            if self.bearer_token_env and os.environ.get(self.bearer_token_env):
                return os.environ[self.bearer_token_env].strip()
            if self.credentials_file and Path(self.credentials_file).expanduser().is_file():
                return Path(self.credentials_file).expanduser().read_text(encoding="utf-8").strip()
            return ""
        if self.mode == "gcloud_adc":
            global _GCLOUD_TOKEN_CACHE
            # Support connected OAuth access token env/file first, then cached gcloud CLI token
            if os.environ.get("CLOUDSDK_AUTH_ACCESS_TOKEN"):
                return os.environ["CLOUDSDK_AUTH_ACCESS_TOKEN"].strip()
            token_file = os.environ.get("CLOUDSDK_AUTH_ACCESS_TOKEN_FILE")
            if token_file and Path(token_file).is_file():
                return Path(token_file).read_text(encoding="utf-8").strip()
            now = time.monotonic()
            with _GCLOUD_CACHE_LOCK:
                if _GCLOUD_TOKEN_CACHE and _GCLOUD_TOKEN_CACHE[1] > now:
                    return _GCLOUD_TOKEN_CACHE[0]
            gcloud = shutil.which("gcloud")
            if not gcloud:
                raise RuntimeError("gcloud CLI not found for gcloud_adc subscription auth")
            proc = subprocess.run(
                [gcloud, "auth", "application-default", "print-access-token"],
                capture_output=True,
                text=True,
                timeout=20,
            )
            if proc.returncode != 0 or not proc.stdout.strip():
                proc = subprocess.run(
                    [gcloud, "auth", "print-access-token"],
                    capture_output=True,
                    text=True,
                    timeout=20,
                )
            if proc.returncode != 0 or not proc.stdout.strip():
                raise RuntimeError(f"Failed to obtain Google OAuth access token: {proc.stderr.strip()}")
            tok = proc.stdout.strip()
            with _GCLOUD_CACHE_LOCK:
                # Google OAuth access tokens are valid for 60 min; cache safely for 40 min
                _GCLOUD_TOKEN_CACHE = (tok, time.monotonic() + 2400.0)
            return tok
        if self.mode == "xinference_file":
            cred_path = Path(self.credentials_file or "~/.config/xinference/credentials.json").expanduser()
            if cred_path.is_file():
                data = json.loads(cred_path.read_text(encoding="utf-8"))
                return str(data.get("api_key", "")).strip()
            return ""
        return ""


class NanoBananaConfig(BaseModel):
    """Google Nano Banana configuration (Interactions API + generateContent + Vertex AI OAuth + Proxy + External Hook)."""

    protocol: Literal["interactions", "generate_content", "vertex_ai", "openai_compat", "external_hook"] = "interactions"
    base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    model: str = "gemini-3.1-flash-image"  # Options: gemini-3-pro-image, gemini-3.1-flash-image, gemini-3.1-flash-lite-image, gemini-2.5-flash-image
    image_size: Literal["1K", "2K", "4K", ""] = "2K"
    auth: AuthConfig = Field(
        default_factory=lambda: AuthConfig(mode="api_key", api_key_env="GEMINI_API_KEY", header_name="x-goog-api-key")
    )
    max_references: int = 10
    describe_references_in_prompt: bool = True
    concurrency: int = 1
    min_request_interval_seconds: float = 3.0
    timeout_seconds: int = 240
    # Vertex AI / Google OAuth project & location settings
    vertex_project: str = ""
    vertex_location: str = "global"
    billing_project: str = ""
    # Optional shell/python hook command when protocol == "external_hook" (receives request JSON path, writes image path)
    external_hook_cmd: str = ""

    def resolved_vertex_project(self) -> str:
        return self.vertex_project or self.billing_project or resolve_gcloud_project()


class ComfyUIConfig(BaseModel):
    """Local or RunPod ComfyUI backend configuration (first-class Anima + SDXL + Flux support)."""

    base_url: str = "http://127.0.0.1:8088"
    auth: AuthConfig = Field(default_factory=lambda: AuthConfig(mode="none"))
    architecture: Literal["anima", "moss_image", "sdxl", "flux", "custom"] = "anima"
    unet_name: str = "oneObsessionBranch_matureAnimaV1.safetensors"
    checkpoint_name: str = ""  # Used for SDXL CheckpointLoaderSimple if architecture == "sdxl"
    clip_name: str = "qwen_3_06b_base.safetensors"
    clip_type: str = "qwen_image"
    clip_device: Literal["cpu", "default"] = "default"
    vae_name: str = "qwen_image_vae.safetensors"
    steps: int = 28
    cfg: float = 4.5
    sampler_name: str = "er_sde"
    scheduler: str = "simple"
    flow_shift: float | None = None  # Optional ModelSamplingAuraFlow shift (e.g. 3.0)
    vae_tiled: bool = False  # False uses seam-free VAEDecode/VAEEncode (fast on 24GB GPUs); True uses Tiled VAE
    vae_tile_size: int = 512
    default_loras: list[dict[str, Any]] = Field(default_factory=list)
    # Anima-native acceleration (ANIMA_BOOSTER custom nodes)
    use_anima_booster: bool = False
    booster_sage_attention: Literal["disabled", "auto"] = "disabled"
    booster_torch_compile: bool = False
    teacache_threshold: float = 0.0  # >0 enables AnimaTeaCache v2 Standard Precise (e.g. 0.15)
    # Anima-Artist-Mixer for chapter-wide consistent artist style locking
    artist_mixer_chain: str = ""  # Comma/newline artist list, e.g. "wlop, ask (askzy)"
    artist_mixer_strength: float = 0.85
    artist_mixer_mode: Literal["adapter", "cross_attn"] = "adapter"
    use_artist_mixer_for_style_tags: bool = False  # Route StyleSpec.artist_tags through AnimaArtistPack automatically
    # Anima LLLite ControlNet (ComfyUI-Anima-LLLite / core ModelPatchLoader + AnimaLLLiteApply)
    anima_lllite_model: str = ""  # e.g. "anima-lllite-any-test-like-v2.safetensors"
    anima_lllite_node: Literal["auto", "sdscripts", "core"] = "auto"
    anima_lllite_strength: float = 0.78
    anima_lllite_start_percent: float = 0.0
    anima_lllite_end_percent: float = 0.78
    anima_lllite_preprocessor: Literal["none", "manga_lineart", "anime_lineart", "canny", "depth"] = "none"
    # Smart manga2manga redraw routing for Anima ("auto" chooses LLLite vs I2I per redraw_mode!)
    redraw_strategy: Literal["auto", "lllite", "i2i", "lllite_i2i", "controlnet"] = "auto"
    # Multi-subject regional conditioning (prevents attribute bleed across distinct characters on 2-3 char panels!)
    enable_regional_conditioning: bool = True
    regional_strength: float = 1.22
    # Native Anima DiT Top-Strip Visual Reference Conditioning (VAEEncode + SetLatentNoiseMask + 5D area prompt)
    # Provides true reference-image + prompt dual control for cross-panel character consistency (zero extra models!)
    enable_visual_reference: bool = True
    visual_reference_strip_height: int = 288
    # Optional ArcAnima/ComfyUI-Anima-Ref-Adapter (Offset-RoPE reference frame injection; auto-used when installed & configured!)
    anima_ref_adapter_model: str = ""  # e.g. "anima_ref_adapter_v2_r64.safetensors"
    anima_ref_guidance: float = 4.5
    anima_ref_guidance_type: Literal["apg", "cfg"] = "apg"
    anima_ref_megapixels: float = 1.0
    anima_ref_start: float = 0.0
    anima_ref_end: float = 0.85
    # Automatic In-Session Character Micro-LoRA Training (Rectified-Flow Anima DiT 280 Kohya layers + Regional Hook LoRAs)
    # Locks micro-details (bangs, horn shape/color, facial bone structure, glasses) across angles, multi-char panels, & 3d_to_2d!
    auto_train_character_loras: bool = False
    char_lora_min_panels: int = 2  # Only train LoRAs for recurring characters appearing in >= N panels
    char_lora_rank: int = 16
    char_lora_alpha: float = 16.0
    char_lora_steps: int = 180
    char_lora_lr: float = 5e-4
    char_lora_resolution: int = 512
    char_lora_strength: float = 0.85
    char_lora_subdir: str = "mangaflow"  # Relative folder under ComfyUI/models/loras/
    comfyui_dir: str = ""  # Optional local ComfyUI root (auto-discovered via /system_stats argv when empty!)
    comfyui_python: str = ""  # Optional ComfyUI Python executable (auto-discovered from comfyui_dir/.venv when empty!)
    # MOSS-Image second-engine settings (requires ComfyUI >= 0.42.0; native TextEncodeMOSSImageEdit on >= 0.49.0)
    moss_use_json_layout: bool = True  # Compile multi-character / whole-page layouts to MOSS native JSON + abs_centralized yxyx BBox
    moss_skip_neg_layer: int | None = 22  # SkipLayerGuidanceDiTSimple single_layers on uncond pass (gracefully skipped if node absent)
    moss_edit_node_mode: Literal["auto", "native", "ostris_edit", "none"] = "auto"  # auto prefers v0.49+ native TextEncodeMOSSImageEdit, else Ostris-Edit
    moss_edit_format: Literal["auto", "ai-toolkit", "ai-toolkit (kv_cache off)", "Moss-Image-Edit"] = "auto"  # Native TextEncodeMOSSImageEdit layout format
    moss_kv_cache: bool = True  # Enable KV-Cache isolated reference attention ("ai-toolkit" native / Ostris kv_cache=True)
    moss_charref_lora: str = ""  # Optional zero-shot character reference LoRA (e.g. "moss_image_charref_v2.safetensors")
    moss_charref_strength: float = 0.90
    moss_image_strength: float = 1.0  # Native TextEncodeMOSSImageEdit vision-token attention weight (1.0=trained equilibrium; >1.1 can echo clones on wide 16:9 solo frames)
    moss_charref_crop_single_view: bool = True  # Auto-isolate single frontal/hero view from multi-view turnaround sheets so ref_kv never echoes clones
    moss_depth_control_lora: str = ""  # Official Color/Depth Control LoRA for ComfyUI v0.49+ MOSSImageControl + DepthAnythingV2 (stacks natively with CharRef v2!)
    moss_depth_control_strength: float = 0.72
    moss_depth_control_end: float = 0.62
    moss_edit_lora: str = ""  # Official OpenMOSS Edit LoRA (edit_format="Moss-Image-Edit") for surgical localized panel retouches
    moss_edit_strength: float = 0.90
    moss_clean_source_bubbles: bool = True  # Auto-suppress legacy comic speech bubbles & caption boxes before DepthAnythingV2 on comic2manga redraws
    moss_control_loras: dict[str, str] = Field(default_factory=dict)  # Map of control type / redraw_mode -> lightweight Control LoRA (~290MB)
    moss_control_strength: float = 0.85
    # Local foreground subject masking via ComfyUI BiRefNet (~0.9s/panel; powers zero-VLM face-safe lettering, pop-out & color DOF!)
    extract_fg_masks: bool = True
    fg_mask_model: str = "birefnet.safetensors"
    # Legacy SDXL/Flux ControlNet & IP-Adapter optional model names
    controlnet_lineart_model: str = ""
    controlnet_strength: float = 0.72
    ipadapter_preset: str = ""
    ipadapter_weight: float = 0.65
    # Optional anime post-upscale (e.g. RealESRGAN_x4plus_anime_6B.pth)
    upscale_model: str = ""
    upscale_target_scale: float = 1.0  # > 1.0 scales output smoothly to w*scale x h*scale after model upscale
    # 24G VRAM orchestration (optional Xinference Qwen unload/reload)
    manage_vram_with_xinference: bool = False
    xinference_url: str = "http://127.0.0.1:19997"
    xinference_model_uid: str = "qwen3.8-27b-uncensored"
    xinference_reload_cmd: str = ""
    comfy_start_cmd: str = ""
    batch_concurrency: int = 1
    timeout_seconds: int = 300
    custom_workflow_t2i: str = ""
    custom_workflow_i2i: str = ""
    custom_workflow_edit: str = ""
    custom_workflow_whole_page: str = ""


class OpenAIImageConfig(BaseModel):
    """Generic cloud image API (OpenAI gpt-image-1, Fal.ai, or OpenAI-compatible proxy)."""

    base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-image-1"
    auth: AuthConfig = Field(default_factory=lambda: AuthConfig(mode="api_key", api_key_env="OPENAI_API_KEY"))
    quality: str = "high"
    concurrency: int = 2
    timeout_seconds: int = 240


class LLMConfig(BaseModel):
    """Multimodal LLM & VLM configuration for script/storyboard direction, manga analysis, and QA review."""

    provider: Literal["gemini", "vertex_ai", "openai_compat", "xinference", "ollama", "cli_codex", "cli_gemini"] = "gemini"
    base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    text_model: str = "gemini-2.5-flash"
    vision_model: str = "gemini-2.5-flash"
    auth: AuthConfig = Field(default_factory=lambda: AuthConfig(mode="api_key", api_key_env="GEMINI_API_KEY"))
    vertex_project: str = ""
    vertex_location: str = "global"
    billing_project: str = ""
    timeout_seconds: int = 240
    temperature: float = 0.5
    max_tokens: int = 16384
    cli_binary: str = ""  # Path to codex or gemini CLI when using subscription CLI auth

    def resolved_vertex_project(self) -> str:
        return self.vertex_project or self.billing_project or resolve_gcloud_project()


class DesuBackboneConfig(BaseModel):
    """Manga Editor Desu tool-backbone integration settings."""

    editor_dir: str = str(Path(__file__).resolve().parents[3] / "manga-editor-desu")
    server_url: str = "http://127.0.0.1:8765"
    auto_export_project: bool = True
    embed_reference_sheets: bool = True


class MangaFlowConfig(BaseModel):
    """Top-level configuration unifying all providers, style defaults, and tool backbone."""

    active_image_provider: Literal["nano_banana", "comfyui", "openai_compat"] = "nano_banana"
    fallback_image_provider: Literal["none", "nano_banana", "comfyui", "openai_compat"] = "none"
    nano_banana: NanoBananaConfig = Field(default_factory=NanoBananaConfig)
    comfyui: ComfyUIConfig = Field(default_factory=ComfyUIConfig)
    openai_image: OpenAIImageConfig = Field(default_factory=OpenAIImageConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    desu: DesuBackboneConfig = Field(default_factory=DesuBackboneConfig)
    max_qa_rounds: int = 2
    qa_pass_threshold: float = 7.8

    @classmethod
    def load(cls, path: str | Path | None = None) -> "MangaFlowConfig":
        """Load configuration from YAML/JSON file with environment overrides.

        Raises FileNotFoundError immediately if an explicit path is provided and does not exist.
        """
        raw: dict[str, Any] = {}
        if path is not None and str(path).strip() != "":
            p = Path(path)
            if not p.is_file():
                raise FileNotFoundError(f"Config file not found: {p}")
            text = p.read_text(encoding="utf-8")
            raw = yaml.safe_load(text) if p.suffix.lower() in {".yaml", ".yml"} else json.loads(text)
            raw = raw or {}
        cfg = cls(**raw)
        # Smart environment auto-detection if keys exist
        if not cfg.nano_banana.auth.api_key and os.environ.get("GOOGLE_API_KEY") and not os.environ.get("GEMINI_API_KEY"):
            cfg.nano_banana.auth.api_key_env = "GOOGLE_API_KEY"
        if cfg.llm.provider == "gemini" and not cfg.llm.auth.api_key and os.environ.get("GOOGLE_API_KEY") and not os.environ.get("GEMINI_API_KEY"):
            cfg.llm.auth.api_key_env = "GOOGLE_API_KEY"
        return cfg

    def save_yaml(self, path: str | Path) -> None:
        Path(path).write_text(
            yaml.safe_dump(self.model_dump(mode="json"), allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
