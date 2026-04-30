"""
Normalize client-provided memories and format prompt lines for the system instruction.
"""

from __future__ import annotations

from typing import Any, List, Optional, Union

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator

from shared.memory.policy import normalize_memory_scope, normalize_memory_type


class UserMemoryItem(BaseModel):
    """Structured memory from the client (IndexedDB)."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    content: str
    memory_type: str = Field(
        default="profile_fact",
        validation_alias=AliasChoices("type", "memory_type"),
    )
    scope: str = "global"
    conversation_id: Optional[str] = None

    @field_validator("content")
    @classmethod
    def strip_content(cls, v: str) -> str:
        return (v or "").strip()

    @field_validator("memory_type", mode="after")
    @classmethod
    def norm_type(cls, v: str) -> str:
        return normalize_memory_type(v)

    @field_validator("scope", mode="after")
    @classmethod
    def norm_scope(cls, v: str) -> str:
        return normalize_memory_scope(v)


def coerce_user_memory_list(value: Any) -> Optional[List[Union[str, UserMemoryItem]]]:
    if value is None:
        return None
    if not isinstance(value, list):
        return None
    out: List[Union[str, UserMemoryItem]] = []
    for item in value:
        if isinstance(item, str):
            s = item.strip()
            if s:
                out.append(s)
        elif isinstance(item, dict):
            try:
                out.append(UserMemoryItem.model_validate(item))
            except Exception:
                continue
        elif isinstance(item, UserMemoryItem):
            out.append(item)
    return out


def filter_memories_by_conversation(
    items: Optional[List[Union[str, UserMemoryItem]]],
    active_conversation_id: Optional[str],
) -> List[Union[str, UserMemoryItem]]:
    """Drop conversation-scoped memories that belong to another thread."""
    if not items:
        return []
    active = str(active_conversation_id) if active_conversation_id is not None else None
    filtered: List[Union[str, UserMemoryItem]] = []
    for item in items:
        if isinstance(item, str):
            filtered.append(item)
            continue
        if item.scope == "conversation":
            if active and item.conversation_id and str(item.conversation_id) == active:
                filtered.append(item)
            # else skip orphaned conversation memories when no id match
        else:
            filtered.append(item)
    return filtered


def format_user_memories_for_prompt_lines(
    items: Optional[List[Union[str, UserMemoryItem]]],
) -> List[str]:
    """Bullet lines for the system prompt (backward compatible with plain strings)."""
    if not items:
        return []
    lines: List[str] = []
    for item in items:
        if isinstance(item, str):
            lines.append(item)
        else:
            label = f"[{item.memory_type}/{item.scope}]"
            lines.append(f"{label} {item.content}".strip())
    return lines


def prepare_user_memories_for_model(
    raw: Any,
    conversation_id: Optional[Union[str, int]] = None,
) -> List[str]:
    """
    Full pipeline: coerce client payload, filter by conversation scope, format lines for the system prompt.
    """
    coerced = coerce_user_memory_list(raw)
    items: List[Union[str, UserMemoryItem]] = coerced if coerced is not None else []
    filtered = filter_memories_by_conversation(items, conversation_id)
    return format_user_memories_for_prompt_lines(filtered)
