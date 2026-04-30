"""
Memory taxonomy and defaults (single source of truth for code).
See docs/MEMORY_POLICY.md for the full policy contract.
"""

from typing import Dict, FrozenSet

# Canonical memory kinds
MEMORY_TYPES: FrozenSet[str] = frozenset(
    {
        "preference",
        "profile_fact",
        "project_context",
        "issue_summary",
        "temporary_instruction",
    }
)

DEFAULT_MEMORY_TYPE = "profile_fact"
DEFAULT_SCOPE = "global"

# Approximate TTL in days for expiry hints (client may enforce)
DEFAULT_TTL_DAYS: Dict[str, int] = {
    "preference": 365 * 3,
    "profile_fact": 365 * 3,
    "project_context": 180,
    "issue_summary": 30,
    "temporary_instruction": 1,
}

# Substrings that indicate likely secrets — reject as memories
SENSITIVE_SUBSTRINGS = (
    "api key",
    "apikey",
    "secret key",
    "private key",
    "password:",
    "passwd",
    "bearer ",
    "authorization:",
    "aws_access",
    "sk-",
    "-----begin",
)


def normalize_memory_type(raw: str | None) -> str:
    if not raw or not isinstance(raw, str):
        return DEFAULT_MEMORY_TYPE
    t = raw.strip().lower().replace("-", "_")
    if t in MEMORY_TYPES:
        return t
    # Common aliases
    aliases = {
        "user_preference": "preference",
        "pref": "preference",
        "fact": "profile_fact",
        "work": "project_context",
        "work_fact": "profile_fact",
        "matter": "project_context",
        "issue": "issue_summary",
        "summary": "issue_summary",
        "temp": "temporary_instruction",
        "one_off": "temporary_instruction",
    }
    return aliases.get(t, DEFAULT_MEMORY_TYPE)


def normalize_memory_scope(raw: str | None) -> str:
    if not raw or not isinstance(raw, str):
        return DEFAULT_SCOPE
    s = raw.strip().lower()
    if s in ("global", "domain", "project", "conversation"):
        return s
    return DEFAULT_SCOPE
