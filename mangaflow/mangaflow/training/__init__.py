"""In-session character consistency LoRA training utilities for local ComfyUI backends."""

from .anima_lora_trainer import (
    build_identity_free_training_caption,
    character_has_asymmetric_traits,
    discover_comfyui_runtime,
    make_character_trigger_token,
    slice_character_sheet_for_lora,
    train_anima_character_lora,
)

__all__ = [
    "build_identity_free_training_caption",
    "character_has_asymmetric_traits",
    "discover_comfyui_runtime",
    "make_character_trigger_token",
    "slice_character_sheet_for_lora",
    "train_anima_character_lora",
]

