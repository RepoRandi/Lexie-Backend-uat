"""
Central model configuration for Lexie.

Change a single variable to switch behaviour across the app:
- DEFAULT_MODEL_TIER: "fast" | "super" — controls the default model everywhere.
- FAST_MODEL / SUPER_MODEL: primary model names (Gemini 2.5 only).

All agent mode, chatbot mode, domain preferences, and document tools use these constants.
"""
from __future__ import annotations

from typing import Optional

# --- Single variable: set to "fast" or "super" to change default model app-wide ---
DEFAULT_MODEL_TIER = "fast"

# --- Primary models (Gemini 2.5 only) ---
FAST_MODEL = "gemini-2.5-flash"
SUPER_MODEL = "gemini-2.5-pro"

# --- Fallback models disabled (single-model policy) ---
FAST_FALLBACK = FAST_MODEL
SUPER_FALLBACK = SUPER_MODEL

# --- SAL Citation Machine: use flash ---
CITATION_MODEL = "gemini-2.5-flash"
CITATION_MODEL_FALLBACK = CITATION_MODEL

# --- Derived: default model and fallback map (used by vertexai_helper and all callers) ---
DEFAULT_MODEL = FAST_MODEL if DEFAULT_MODEL_TIER == "fast" else SUPER_MODEL
DEFAULT_FALLBACK = FAST_FALLBACK if DEFAULT_MODEL_TIER == "fast" else SUPER_FALLBACK

MODEL_FALLBACK = {}

# --- Translation: dedicated model for document translation (business/formatting-aware) ---
TRANSLATE_MODEL = "gemini-2.5-pro"


def get_model_for_tier(tier: str) -> str:
    """Return primary model for tier: 'fast' -> FAST_MODEL, 'super' -> SUPER_MODEL."""
    return FAST_MODEL if tier == "fast" else SUPER_MODEL


def get_fallback_for_model(model: str) -> Optional[str]:
    """Return fallback model for a given primary model, or None if no fallback."""
    return MODEL_FALLBACK.get(model)
