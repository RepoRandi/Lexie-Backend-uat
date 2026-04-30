"""
Pydantic models for paragraph fingerprinting and conflict detection.

These models define the contract between frontend and backend for:
- Tracking paragraph state at suggestion generation time
- Validating suggestions before application
- Detecting and reporting conflicts

Usage:
    from shared.models.fingerprint import (
        ParagraphFingerprint,
        DocumentBaseState,
        ValidationRequest,
        ValidationResponse,
        ConflictDetail,
    )
"""

from pydantic import BaseModel, Field, field_validator
from typing import List, Optional, Dict, Any, Literal
from enum import Enum
from datetime import datetime


class ConflictType(str, Enum):
    """Types of conflicts that can occur between suggestion base and current state."""
    
    NONE = "none"
    """No conflict - hash matches exactly."""
    
    MINOR_EDIT = "minor_edit"
    """Paragraph was slightly modified (>85% similarity) - can auto-remap."""
    
    MAJOR_EDIT = "major_edit"
    """Paragraph was significantly modified (50-85% similarity) - needs user decision."""
    
    PARAGRAPH_DELETED = "deleted"
    """Target paragraph no longer exists in document."""
    
    PARAGRAPH_MOVED = "moved"
    """Paragraph found at different position (by fuzzy match)."""
    
    CONTENT_REPLACED = "content_replaced"
    """Paragraph content completely replaced (<50% similarity)."""
    
    UNRESOLVABLE = "unresolvable"
    """Cannot determine appropriate action - suggest regenerate."""


class ResolutionOption(str, Enum):
    """Available options for resolving conflicts."""
    
    APPLY_ANYWAY = "apply_anyway"
    """Apply the suggestion despite the conflict."""
    
    APPLY_TO_CURRENT = "apply_to_current"
    """Apply suggestion adapted to current paragraph state."""
    
    REGENERATE = "regenerate"
    """Regenerate the suggestion with current document state."""
    
    SKIP = "skip"
    """Skip this specific card/change."""
    
    CANCEL = "cancel"
    """Cancel the entire suggestion application."""


class ParagraphFingerprint(BaseModel):
    """
    Fingerprint data for a single paragraph.
    
    Contains the paragraph ID, content hash, and optionally the text content.
    Used for tracking paragraph state and detecting changes.
    """
    
    id: str = Field(
        ...,
        description="Paragraph identifier (e.g., 'para-0', 'list-1')",
        examples=["para-0", "para-1", "list-0"]
    )
    
    hash: str = Field(
        ...,
        description="16-character SHA-256 hash of normalized paragraph text",
        min_length=16,
        max_length=16,
        examples=["a1b2c3d4e5f67890"]
    )
    
    text: Optional[str] = Field(
        None,
        description="Original paragraph text (optional, for debugging/display)"
    )
    
    char_count: Optional[int] = Field(
        None,
        description="Character count of the paragraph",
        ge=0
    )
    
    @field_validator('hash')
    @classmethod
    def validate_hash_format(cls, v: str) -> str:
        """Validate hash is hexadecimal."""
        if not all(c in '0123456789abcdef' for c in v.lower()):
            raise ValueError('Hash must be hexadecimal')
        return v.lower()


class ParagraphWithHash(BaseModel):
    """
    Paragraph data with text and hash for request payloads.
    
    Used when frontend sends paragraph map with pre-computed hashes.
    """
    
    text: str = Field(
        ...,
        description="Paragraph text content"
    )
    
    hash: str = Field(
        ...,
        description="16-character SHA-256 hash of normalized text",
        min_length=16,
        max_length=16
    )
    
    @field_validator('hash')
    @classmethod
    def validate_hash_format(cls, v: str) -> str:
        """Validate hash is hexadecimal."""
        if not all(c in '0123456789abcdef' for c in v.lower()):
            raise ValueError('Hash must be hexadecimal')
        return v.lower()


class DocumentBaseState(BaseModel):
    """
    Complete document state at suggestion generation time.
    
    This state is returned when a suggestion is generated and must be
    sent back when applying the suggestion for conflict detection.
    """
    
    suggestion_id: str = Field(
        ...,
        description="Unique identifier for this suggestion",
        examples=["sug_abc123def456"]
    )
    
    doc_version: int = Field(
        default=1,
        description="Document version counter at generation time",
        ge=1
    )
    
    doc_fingerprint: str = Field(
        ...,
        description="Composite hash of entire document state",
        min_length=16,
        max_length=16
    )
    
    paragraphs: List[ParagraphFingerprint] = Field(
        default_factory=list,
        description="List of paragraph fingerprints"
    )
    
    paragraph_count: int = Field(
        ...,
        description="Total number of paragraphs",
        ge=0
    )
    
    generated_at: str = Field(
        ...,
        description="ISO 8601 timestamp when suggestion was generated",
        examples=["2024-01-20T10:00:00+00:00"]
    )
    
    expires_at: str = Field(
        ...,
        description="ISO 8601 timestamp when suggestion expires",
        examples=["2024-01-20T10:30:00+00:00"]
    )


class CurrentParagraphState(BaseModel):
    """
    Current state of a paragraph for validation requests.
    
    Sent by frontend when applying suggestions to check for conflicts.
    """
    
    id: str = Field(
        ...,
        description="Paragraph identifier"
    )
    
    hash: str = Field(
        ...,
        description="Current hash of paragraph text",
        min_length=16,
        max_length=16
    )
    
    text: Optional[str] = Field(
        None,
        description="Current paragraph text (required for fuzzy matching)"
    )


class ConflictDetail(BaseModel):
    """
    Detailed information about a specific conflict.
    
    Provides all context needed for frontend to display conflict
    and allow user to make informed decision.
    """
    
    paragraph_id: str = Field(
        ...,
        description="ID of the conflicting paragraph"
    )
    
    conflict_type: ConflictType = Field(
        ...,
        description="Type of conflict detected"
    )
    
    similarity: Optional[float] = Field(
        None,
        description="Similarity ratio between base and current (0.0 to 1.0)",
        ge=0.0,
        le=1.0
    )
    
    base_text: Optional[str] = Field(
        None,
        description="Paragraph text at suggestion generation time"
    )
    
    current_text: Optional[str] = Field(
        None,
        description="Current paragraph text"
    )
    
    suggestion_text: Optional[str] = Field(
        None,
        description="Suggested replacement text from AI"
    )
    
    matched_paragraph_id: Optional[str] = Field(
        None,
        description="ID of matched paragraph if moved/fuzzy matched"
    )
    
    resolution_options: List[ResolutionOption] = Field(
        default_factory=lambda: [ResolutionOption.APPLY_ANYWAY, ResolutionOption.REGENERATE, ResolutionOption.CANCEL],
        description="Available resolution options for this conflict"
    )
    
    message: Optional[str] = Field(
        None,
        description="Human-readable description of the conflict"
    )


class RemappedCard(BaseModel):
    """
    Result of successfully remapping a suggestion card.
    
    Returned when a card can be applied, possibly to a different
    paragraph than originally targeted.
    """
    
    paragraph_id: str = Field(
        ...,
        description="Original target paragraph ID"
    )
    
    remapped_to: Optional[str] = Field(
        None,
        description="New target paragraph ID if remapped, None if unchanged"
    )
    
    operation: str = Field(
        ...,
        description="Operation type (modification, full_delete, full_insert)"
    )
    
    remap_status: Literal["exact_match", "fuzzy_match", "positional_match"] = Field(
        ...,
        description="How the paragraph was matched"
    )
    
    confidence: float = Field(
        ...,
        description="Confidence in the match (0.0 to 1.0)",
        ge=0.0,
        le=1.0
    )
    
    warning: Optional[str] = Field(
        None,
        description="Warning message if match is uncertain"
    )


class ValidationRequest(BaseModel):
    """
    Request to validate a suggestion before application.
    
    Frontend sends this before applying suggestion cards to detect conflicts.
    """
    
    suggestion_id: str = Field(
        ...,
        description="ID of the suggestion being validated"
    )
    
    base_state: DocumentBaseState = Field(
        ...,
        description="Document state when suggestion was generated"
    )
    
    current_state: List[CurrentParagraphState] = Field(
        ...,
        description="Current document paragraph states"
    )
    
    cards: Optional[List[Dict[str, Any]]] = Field(
        None,
        description="Tracked change cards to validate"
    )
    
    strict_mode: bool = Field(
        default=False,
        description="If true, any hash mismatch is a conflict. If false, uses fuzzy matching."
    )


class ValidationResponse(BaseModel):
    """
    Response from suggestion validation.
    
    Indicates whether the suggestion can be safely applied and provides
    details about any conflicts detected.
    """
    
    status: Literal["valid", "conflict", "expired", "error"] = Field(
        ...,
        description="Overall validation status"
    )
    
    is_stale: bool = Field(
        ...,
        description="Whether the suggestion is stale (document changed)"
    )
    
    suggestion_id: str = Field(
        ...,
        description="ID of the validated suggestion"
    )
    
    remapped_cards: Optional[List[RemappedCard]] = Field(
        None,
        description="Successfully remapped cards (if status=valid)"
    )
    
    conflicts: Optional[List[ConflictDetail]] = Field(
        None,
        description="Conflict details (if status=conflict)"
    )
    
    hash_comparison: Optional[Dict[str, Any]] = Field(
        None,
        description="Detailed hash comparison results"
    )
    
    message: Optional[str] = Field(
        None,
        description="Human-readable summary message"
    )
    
    can_force_apply: bool = Field(
        default=False,
        description="Whether user can choose to apply despite conflicts"
    )


class EditLexieResponseExtension(BaseModel):
    """
    Extension fields added to /edit-lexie response for fingerprinting.
    
    These fields are added to the existing response, not replacing it.
    """
    
    suggestion_id: str = Field(
        ...,
        description="Unique identifier for this suggestion"
    )
    
    base_state: DocumentBaseState = Field(
        ...,
        description="Document state snapshot for conflict detection"
    )


class AgentPostprocessRequestExtension(BaseModel):
    """
    Extension fields for /agent-postprocess request.
    
    These optional fields enable hash validation during post-processing.
    """
    
    paragraph_map_with_hashes: Optional[Dict[str, ParagraphWithHash]] = Field(
        None,
        description="Paragraph map with pre-computed hashes"
    )
    
    validate_hashes: bool = Field(
        default=False,
        description="Whether to validate paragraph hashes"
    )
    
    base_state: Optional[DocumentBaseState] = Field(
        None,
        description="Base state for validation"
    )


class HashValidationResult(BaseModel):
    """
    Result of hash validation in post-processing.
    """
    
    all_valid: bool = Field(
        ...,
        description="Whether all paragraph hashes matched"
    )
    
    details: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Per-paragraph validation details"
    )
    
    mismatched_paragraphs: List[str] = Field(
        default_factory=list,
        description="IDs of paragraphs with hash mismatches"
    )
