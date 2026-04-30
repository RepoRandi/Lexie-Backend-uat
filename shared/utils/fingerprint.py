"""
Paragraph fingerprinting utilities for suggestion conflict detection.

This module provides hash-based fingerprinting for paragraphs and documents,
enabling detection of changes between suggestion generation and application time.

Usage:
    from shared.utils.fingerprint import (
        compute_paragraph_hash,
        compute_document_fingerprint,
        normalize_for_hash,
        create_paragraph_fingerprint,
        create_document_base_state,
        validate_paragraph_hash,
    )

    # Single paragraph
    hash = compute_paragraph_hash("Hello World")
    
    # Document with multiple paragraphs
    paragraph_map = {"para-0": "First paragraph", "para-1": "Second paragraph"}
    base_state = create_document_base_state(paragraph_map)
"""

import hashlib
import re
import uuid
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Optional, Any, Tuple
import logging

logger = logging.getLogger(__name__)

# Constants
HASH_LENGTH = 16  # Truncated SHA-256 (64 bits = 16 hex chars)
DEFAULT_EXPIRY_MINUTES = 30  # Suggestions expire after 30 minutes


def normalize_for_hash(text: str) -> str:
    """
    Normalize text for consistent hashing.
    
    Ensures that semantically equivalent text produces the same hash,
    regardless of whitespace variations or formatting differences.
    
    Normalization steps:
    1. Handle None/empty input
    2. Convert to string if needed
    3. Normalize Unicode (NFC form)
    4. Replace all whitespace sequences with single space
    5. Strip leading/trailing whitespace
    6. Lowercase for case-insensitive comparison
    
    Args:
        text: The text to normalize
        
    Returns:
        Normalized text string suitable for hashing
        
    Examples:
        >>> normalize_for_hash("  Hello   World  ")
        'hello world'
        >>> normalize_for_hash("Hello\\n\\nWorld")
        'hello world'
        >>> normalize_for_hash("HELLO world")
        'hello world'
    """
    if text is None:
        return ""
    
    if not isinstance(text, str):
        text = str(text)
    
    # Normalize Unicode to NFC form (composed characters)
    import unicodedata
    text = unicodedata.normalize('NFC', text)
    
    # Replace all whitespace (spaces, tabs, newlines, etc.) with single space
    text = re.sub(r'\s+', ' ', text)
    
    # Strip leading/trailing whitespace
    text = text.strip()
    
    # Lowercase for case-insensitive comparison
    text = text.lower()
    
    return text


def compute_paragraph_hash(text: str, include_original: bool = False) -> str:
    """
    Compute a stable hash for paragraph text.
    
    Uses SHA-256 truncated to 16 characters (64 bits) for:
    - Sufficient collision resistance for document-scale data
    - Compact enough for network transfer
    - Fast computation
    
    Args:
        text: The paragraph text to hash
        include_original: If True, returns tuple of (hash, normalized_text)
        
    Returns:
        16-character hexadecimal hash string
        If include_original=True, returns (hash, normalized_text) tuple
        
    Examples:
        >>> compute_paragraph_hash("Hello World")
        'b94d27b9934d3e08'  # Example hash
        >>> compute_paragraph_hash("  Hello   World  ")  # Same hash
        'b94d27b9934d3e08'
    """
    normalized = normalize_for_hash(text)
    
    # Compute SHA-256 hash
    hash_bytes = hashlib.sha256(normalized.encode('utf-8')).hexdigest()
    
    # Truncate to HASH_LENGTH characters
    truncated_hash = hash_bytes[:HASH_LENGTH]
    
    if include_original:
        return truncated_hash, normalized
    
    return truncated_hash


def compute_document_fingerprint(paragraph_map: Dict[str, str]) -> str:
    """
    Compute a fingerprint for an entire document based on all paragraphs.
    
    Creates a composite hash that changes if any paragraph changes,
    useful for quick staleness detection.
    
    Args:
        paragraph_map: Dictionary mapping paragraph IDs to text
                       e.g., {"para-0": "First para", "para-1": "Second para"}
        
    Returns:
        16-character hexadecimal hash representing the document state
        
    Examples:
        >>> doc = {"para-0": "Hello", "para-1": "World"}
        >>> compute_document_fingerprint(doc)
        'a1b2c3d4e5f67890'  # Example hash
    """
    if not paragraph_map:
        return compute_paragraph_hash("")
    
    # Sort by paragraph ID for consistent ordering
    sorted_ids = sorted(paragraph_map.keys(), key=_paragraph_sort_key)
    
    # Concatenate all paragraph hashes
    combined = ""
    for para_id in sorted_ids:
        text = paragraph_map.get(para_id, "")
        para_hash = compute_paragraph_hash(text)
        combined += f"{para_id}:{para_hash};"
    
    # Hash the combined string
    return hashlib.sha256(combined.encode('utf-8')).hexdigest()[:HASH_LENGTH]


def _paragraph_sort_key(para_id: str) -> Tuple[str, int]:
    """
    Sort key for paragraph IDs to ensure consistent ordering.
    
    Handles IDs like "para-0", "para-10", "list-5", etc.
    Sorts by type first, then by number.
    """
    match = re.match(r'^([a-zA-Z]+)-(\d+)$', para_id)
    if match:
        prefix = match.group(1)
        number = int(match.group(2))
        return (prefix, number)
    # Fallback for non-standard IDs
    return (para_id, 0)


def validate_paragraph_hash(text: str, expected_hash: str) -> bool:
    """
    Validate that text matches an expected hash.
    
    Args:
        text: The current paragraph text
        expected_hash: The hash to compare against
        
    Returns:
        True if the computed hash matches the expected hash
        
    Examples:
        >>> hash = compute_paragraph_hash("Hello World")
        >>> validate_paragraph_hash("Hello World", hash)
        True
        >>> validate_paragraph_hash("Different text", hash)
        False
    """
    if not expected_hash:
        return False
    
    computed_hash = compute_paragraph_hash(text)
    return computed_hash == expected_hash


def create_paragraph_fingerprint(
    para_id: str,
    text: str,
    include_text: bool = True
) -> Dict[str, Any]:
    """
    Create a complete fingerprint object for a paragraph.
    
    Args:
        para_id: The paragraph identifier (e.g., "para-0", "list-1")
        text: The paragraph text
        include_text: Whether to include the original text in the result
        
    Returns:
        Dictionary with paragraph fingerprint data:
        {
            "id": "para-0",
            "hash": "a1b2c3d4e5f67890",
            "text": "Original text...",  # Only if include_text=True
            "char_count": 42
        }
    """
    para_hash = compute_paragraph_hash(text)
    
    result = {
        "id": para_id,
        "hash": para_hash,
        "char_count": len(text) if text else 0,
    }
    
    if include_text:
        result["text"] = text
    
    return result


def create_paragraph_fingerprints(
    paragraph_map: Dict[str, str],
    include_text: bool = False
) -> List[Dict[str, Any]]:
    """
    Create fingerprints for all paragraphs in a document.
    
    Args:
        paragraph_map: Dictionary mapping paragraph IDs to text
        include_text: Whether to include original text in each fingerprint
        
    Returns:
        List of paragraph fingerprint dictionaries, sorted by paragraph ID
    """
    if not paragraph_map:
        return []
    
    fingerprints = []
    sorted_ids = sorted(paragraph_map.keys(), key=_paragraph_sort_key)
    
    for para_id in sorted_ids:
        text = paragraph_map.get(para_id, "")
        fingerprint = create_paragraph_fingerprint(para_id, text, include_text)
        fingerprints.append(fingerprint)
    
    return fingerprints


def create_document_base_state(
    paragraph_map: Dict[str, str],
    doc_version: int = 1,
    suggestion_id: Optional[str] = None,
    expiry_minutes: int = DEFAULT_EXPIRY_MINUTES,
    include_text: bool = False
) -> Dict[str, Any]:
    """
    Create a complete document base state for suggestion tracking.
    
    This state is generated when a suggestion is created and used
    to detect conflicts when the suggestion is applied.
    
    Args:
        paragraph_map: Dictionary mapping paragraph IDs to text
        doc_version: Document version counter
        suggestion_id: Optional suggestion ID (generated if not provided)
        expiry_minutes: Minutes until the suggestion expires
        include_text: Whether to include paragraph text in fingerprints
        
    Returns:
        Complete base state dictionary:
        {
            "suggestion_id": "sug_abc123...",
            "doc_version": 1,
            "doc_fingerprint": "a1b2c3d4e5f67890",
            "paragraphs": [...],
            "paragraph_count": 5,
            "generated_at": "2024-01-20T10:00:00Z",
            "expires_at": "2024-01-20T10:30:00Z"
        }
    """
    now = datetime.now(timezone.utc)
    expires = now + timedelta(minutes=expiry_minutes)
    
    # Generate suggestion ID if not provided
    if not suggestion_id:
        suggestion_id = f"sug_{uuid.uuid4().hex[:12]}"
    
    # Create paragraph fingerprints
    paragraphs = create_paragraph_fingerprints(paragraph_map, include_text)
    
    # Compute document-level fingerprint
    doc_fingerprint = compute_document_fingerprint(paragraph_map)
    
    return {
        "suggestion_id": suggestion_id,
        "doc_version": doc_version,
        "doc_fingerprint": doc_fingerprint,
        "paragraphs": paragraphs,
        "paragraph_count": len(paragraphs),
        "generated_at": now.isoformat(),
        "expires_at": expires.isoformat(),
    }


def is_base_state_expired(base_state: Dict[str, Any]) -> bool:
    """
    Check if a base state has expired.
    
    Args:
        base_state: The base state dictionary with expires_at field
        
    Returns:
        True if the base state has expired
    """
    expires_at_str = base_state.get("expires_at")
    if not expires_at_str:
        return True  # No expiry = assume expired
    
    try:
        expires_at = datetime.fromisoformat(expires_at_str.replace('Z', '+00:00'))
        now = datetime.now(timezone.utc)
        return now > expires_at
    except (ValueError, TypeError) as e:
        logger.warning(f"Invalid expires_at format: {expires_at_str}, error: {e}")
        return True


def extract_paragraph_hashes(base_state: Dict[str, Any]) -> Dict[str, str]:
    """
    Extract a simple paragraph_id -> hash mapping from base state.
    
    Args:
        base_state: The base state dictionary with paragraphs list
        
    Returns:
        Dictionary mapping paragraph IDs to their hashes
    """
    paragraphs = base_state.get("paragraphs", [])
    return {p["id"]: p["hash"] for p in paragraphs if "id" in p and "hash" in p}


def compare_paragraph_hashes(
    base_hashes: Dict[str, str],
    current_hashes: Dict[str, str]
) -> Dict[str, Any]:
    """
    Compare two sets of paragraph hashes and identify differences.
    
    Args:
        base_hashes: Original paragraph hashes (at suggestion time)
        current_hashes: Current paragraph hashes (at apply time)
        
    Returns:
        Comparison result dictionary:
        {
            "all_match": False,
            "matched": ["para-0", "para-2"],
            "modified": ["para-1"],
            "deleted": ["para-3"],
            "added": ["para-4"],
            "total_base": 4,
            "total_current": 4
        }
    """
    base_ids = set(base_hashes.keys())
    current_ids = set(current_hashes.keys())
    
    matched = []
    modified = []
    
    # Check paragraphs that exist in both
    common_ids = base_ids & current_ids
    for para_id in common_ids:
        if base_hashes[para_id] == current_hashes[para_id]:
            matched.append(para_id)
        else:
            modified.append(para_id)
    
    # Identify deleted and added paragraphs
    deleted = list(base_ids - current_ids)
    added = list(current_ids - base_ids)
    
    # Sort all lists for consistent output
    matched = sorted(matched, key=_paragraph_sort_key)
    modified = sorted(modified, key=_paragraph_sort_key)
    deleted = sorted(deleted, key=_paragraph_sort_key)
    added = sorted(added, key=_paragraph_sort_key)
    
    return {
        "all_match": len(modified) == 0 and len(deleted) == 0 and len(added) == 0,
        "matched": matched,
        "modified": modified,
        "deleted": deleted,
        "added": added,
        "total_base": len(base_hashes),
        "total_current": len(current_hashes),
    }


def quick_staleness_check(
    base_state: Dict[str, Any],
    current_paragraph_map: Dict[str, str]
) -> Dict[str, Any]:
    """
    Perform a quick staleness check using document-level fingerprints.
    
    This is faster than comparing all paragraphs individually and is
    useful for early rejection of clearly stale suggestions.
    
    Args:
        base_state: The base state from suggestion generation
        current_paragraph_map: Current document paragraphs
        
    Returns:
        Staleness check result:
        {
            "is_stale": True/False,
            "reason": "expired" | "doc_changed" | "paragraph_count_changed" | None,
            "base_fingerprint": "...",
            "current_fingerprint": "...",
            "needs_detailed_check": True/False
        }
    """
    result = {
        "is_stale": False,
        "reason": None,
        "base_fingerprint": base_state.get("doc_fingerprint"),
        "current_fingerprint": None,
        "needs_detailed_check": False,
    }
    
    # Check expiration first
    if is_base_state_expired(base_state):
        result["is_stale"] = True
        result["reason"] = "expired"
        return result
    
    # Check paragraph count
    base_count = base_state.get("paragraph_count", 0)
    current_count = len(current_paragraph_map)
    if base_count != current_count:
        result["is_stale"] = True
        result["reason"] = "paragraph_count_changed"
        result["needs_detailed_check"] = True
        return result
    
    # Check document fingerprint
    current_fingerprint = compute_document_fingerprint(current_paragraph_map)
    result["current_fingerprint"] = current_fingerprint
    
    if current_fingerprint != base_state.get("doc_fingerprint"):
        result["is_stale"] = True
        result["reason"] = "doc_changed"
        result["needs_detailed_check"] = True
        return result
    
    return result


# Utility function for hashing paragraph map with text
def hash_paragraph_map(paragraph_map: Dict[str, str]) -> Dict[str, Dict[str, str]]:
    """
    Convert a simple paragraph_map to one with hashes included.
    
    Args:
        paragraph_map: Dictionary mapping paragraph IDs to text
                       e.g., {"para-0": "Hello", "para-1": "World"}
        
    Returns:
        Dictionary with text and hash for each paragraph:
        {
            "para-0": {"text": "Hello", "hash": "abc123..."},
            "para-1": {"text": "World", "hash": "def456..."}
        }
    """
    result = {}
    for para_id, text in paragraph_map.items():
        result[para_id] = {
            "text": text,
            "hash": compute_paragraph_hash(text),
        }
    return result
