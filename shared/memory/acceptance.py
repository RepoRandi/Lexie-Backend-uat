"""
Deterministic gates before emitting a memory chunk to the client.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from shared.memory.policy import (
    DEFAULT_MEMORY_TYPE,
    DEFAULT_SCOPE,
    DEFAULT_TTL_DAYS,
    SENSITIVE_SUBSTRINGS,
    normalize_memory_scope,
    normalize_memory_type,
)


@dataclass
class MemoryAcceptanceResult:
    accepted: bool
    content: str
    memory_type: str
    memory_scope: str
    reason: str = ""


def _looks_sensitive(text: str) -> bool:
    lower = text.lower()
    return any(s in lower for s in SENSITIVE_SUBSTRINGS)


def _looks_like_secret_token(text: str) -> bool:
    # Long hex/base64-ish strings often keys
    if re.search(r"\b[a-f0-9]{32,}\b", text, re.I):
        return True
    if re.search(r"\b[A-Za-z0-9+/]{40,}={0,2}\b", text):
        return True
    return False


def evaluate_memory_candidate(
    content: str,
    *,
    memory_type: str | None = None,
    memory_scope: str | None = None,
) -> MemoryAcceptanceResult:
    """
    Decide whether a model-proposed memory should be sent to the client for persistence.
    """
    raw = (content or "").strip()
    if not raw:
        return MemoryAcceptanceResult(
            False, "", DEFAULT_MEMORY_TYPE, DEFAULT_SCOPE, reason="empty"
        )

    if len(raw) > 4000:
        return MemoryAcceptanceResult(
            False, "", DEFAULT_MEMORY_TYPE, DEFAULT_SCOPE, reason="too_long"
        )

    mtype = normalize_memory_type(memory_type)
    mscope = normalize_memory_scope(memory_scope)

    if _looks_sensitive(raw) or _looks_like_secret_token(raw):
        return MemoryAcceptanceResult(
            False, "", mtype, mscope, reason="sensitive"
        )

    # Do not persist raw one-off task lines unless explicitly temporary (still allow short prefs)
    if mtype == "temporary_instruction" and len(raw) > 800:
        return MemoryAcceptanceResult(
            False, "", mtype, mscope, reason="temporary_too_long"
        )

    # Normalize whitespace
    normalized = re.sub(r"\s+", " ", raw).strip()

    return MemoryAcceptanceResult(
        True,
        normalized,
        mtype,
        mscope,
        reason="ok",
    )


def ttl_days_for_type(memory_type: str) -> int:
    return DEFAULT_TTL_DAYS.get(memory_type, DEFAULT_TTL_DAYS["profile_fact"])
