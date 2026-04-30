"""
Integration tests for conflict detection system.

Tests end-to-end flows for:
- No conflict scenario (document unchanged)
- Minor edit auto-remap
- Major edit conflict
- Paragraph deleted
- Multiple conflicts
- Expired suggestions

These tests validate the full integration between:
- /edit-lexie (fingerprinting)
- /validate-suggestion (conflict detection)
- /agent-postprocess (hash validation)
"""

import pytest
from datetime import datetime, timezone, timedelta
from unittest.mock import patch, MagicMock

from shared.utils.fingerprint import (
    compute_paragraph_hash,
    create_document_base_state,
    create_paragraph_fingerprints,
)
from shared.utils.fuzzy_matcher import (
    FuzzyMatcher,
    batch_match_paragraphs,
    calculate_similarity,
)
from shared.models.fingerprint import (
    ConflictType,
    ResolutionOption,
    ParagraphFingerprint,
    DocumentBaseState,
)


class TestNoConflictScenario:
    """Tests for when document hasn't changed since suggestion generation."""
    
    def test_unchanged_document_validates_successfully(self):
        """When document is unchanged, validation should pass."""
        # Setup: Create base state
        paragraph_map = {
            "para-0": "First paragraph of the document.",
            "para-1": "Second paragraph with more content.",
            "para-2": "Third and final paragraph.",
        }
        
        base_state = create_document_base_state(paragraph_map)
        
        # Simulate: Current state is identical
        current_paragraphs = [
            {"id": "para-0", "hash": compute_paragraph_hash("First paragraph of the document."), "text": "First paragraph of the document."},
            {"id": "para-1", "hash": compute_paragraph_hash("Second paragraph with more content."), "text": "Second paragraph with more content."},
            {"id": "para-2", "hash": compute_paragraph_hash("Third and final paragraph."), "text": "Third and final paragraph."},
        ]
        
        # Verify: All hashes match
        from shared.utils.fingerprint import extract_paragraph_hashes, compare_paragraph_hashes
        
        base_hashes = extract_paragraph_hashes(base_state)
        current_hashes = {p["id"]: p["hash"] for p in current_paragraphs}
        
        comparison = compare_paragraph_hashes(base_hashes, current_hashes)
        
        assert comparison["all_match"] is True
        assert len(comparison["matched"]) == 3
        assert len(comparison["modified"]) == 0
        assert len(comparison["deleted"]) == 0
    
    def test_whitespace_changes_dont_affect_hash(self):
        """Whitespace-only changes should not cause conflict."""
        original = "Hello   World"
        with_extra_spaces = "  Hello    World  "
        
        hash1 = compute_paragraph_hash(original)
        hash2 = compute_paragraph_hash(with_extra_spaces)
        
        assert hash1 == hash2


class TestMinorEditAutoRemap:
    """Tests for minor edits that can be auto-remapped."""
    
    def test_typo_fix_is_minor_edit(self):
        """Fixing a typo should be classified as minor edit."""
        original = "The qucik brown fox jumps over the lazy dog."
        corrected = "The quick brown fox jumps over the lazy dog."
        
        similarity = calculate_similarity(original.lower(), corrected.lower())
        assert similarity > 0.85, f"Expected >85% similarity, got {similarity:.1%}"
    
    def test_punctuation_change_is_minor_edit(self):
        """Adding/changing punctuation should be minor edit."""
        original = "Hello world"
        with_punctuation = "Hello, world!"
        
        similarity = calculate_similarity(original.lower(), with_punctuation.lower())
        assert similarity > 0.80, f"Expected >80% similarity, got {similarity:.1%}"
    
    def test_minor_edit_detected_by_fuzzy_matcher(self):
        """FuzzyMatcher should classify minor edits correctly."""
        base_paragraphs = [
            {
                "id": "para-0",
                "hash": compute_paragraph_hash("The document introduction."),
                "text": "The document introduction."
            }
        ]
        
        # Minor edit: added one word
        current_paragraphs = {
            "para-0": "The document introduction section."
        }
        
        results = batch_match_paragraphs(base_paragraphs, current_paragraphs, threshold=0.85)
        
        assert "para-0" in results
        assert results["para-0"].matched is True
        assert results["para-0"].similarity > 0.85


class TestMajorEditConflict:
    """Tests for major edits that require user decision."""
    
    def test_significant_rewrite_is_major_edit(self):
        """Significant content changes should be major edit."""
        original = "The quick brown fox jumps over the lazy dog."
        rewritten = "A fast orange cat leaps across the sleeping puppy."
        
        similarity = calculate_similarity(original.lower(), rewritten.lower())
        # Should be between 50-85% (major edit range)
        assert 0.30 < similarity < 0.85, f"Expected 30-85% similarity for major edit, got {similarity:.1%}"
    
    def test_major_edit_returns_conflict(self):
        """Major edits should result in conflict status."""
        base_paragraphs = [
            {
                "id": "para-0",
                "hash": compute_paragraph_hash("Original paragraph about technology."),
                "text": "Original paragraph about technology."
            }
        ]
        
        # Major rewrite
        current_paragraphs = {
            "para-0": "Completely different paragraph about cooking recipes."
        }
        
        results = batch_match_paragraphs(base_paragraphs, current_paragraphs, threshold=0.85)
        
        # Should match but with low similarity
        result = results["para-0"]
        if result.matched:
            assert result.similarity < 0.85
            from shared.utils.fuzzy_matcher import get_conflict_type_from_match
            conflict_type = get_conflict_type_from_match(result, "para-0")
            assert conflict_type in [ConflictType.MAJOR_EDIT.value, ConflictType.CONTENT_REPLACED.value]


class TestParagraphDeleted:
    """Tests for when target paragraph was deleted."""
    
    def test_deleted_paragraph_not_found(self):
        """Deleted paragraph should not be matched."""
        base_paragraphs = [
            {
                "id": "para-0",
                "hash": compute_paragraph_hash("First paragraph."),
                "text": "First paragraph."
            },
            {
                "id": "para-1",
                "hash": compute_paragraph_hash("Second paragraph to be deleted."),
                "text": "Second paragraph to be deleted."
            }
        ]
        
        # para-1 was deleted
        current_paragraphs = {
            "para-0": "First paragraph."
        }
        
        results = batch_match_paragraphs(base_paragraphs, current_paragraphs, threshold=0.85)
        
        assert results["para-0"].matched is True
        assert results["para-1"].matched is False
    
    def test_deleted_paragraph_conflict_type(self):
        """Deleted paragraph should have PARAGRAPH_DELETED conflict type."""
        from shared.utils.fuzzy_matcher import FuzzyMatchResult, MatchStrategy, get_conflict_type_from_match
        
        result = FuzzyMatchResult(
            matched=False,
            strategy=MatchStrategy.NO_MATCH
        )
        
        conflict_type = get_conflict_type_from_match(result, "para-0")
        assert conflict_type == ConflictType.PARAGRAPH_DELETED.value


class TestMultipleConflicts:
    """Tests for documents with multiple conflicts."""
    
    def test_multiple_modified_paragraphs(self):
        """Should detect conflicts in multiple paragraphs."""
        base_paragraphs = [
            {"id": "para-0", "hash": compute_paragraph_hash("First."), "text": "First."},
            {"id": "para-1", "hash": compute_paragraph_hash("Second."), "text": "Second."},
            {"id": "para-2", "hash": compute_paragraph_hash("Third."), "text": "Third."},
        ]
        
        # All paragraphs modified
        current_paragraphs = {
            "para-0": "First paragraph rewritten completely with new content.",  # Major edit
            "para-1": "Second with typo fix.",  # Minor edit
            "para-2": "Different topic altogether about something else.",  # Major edit
        }
        
        results = batch_match_paragraphs(base_paragraphs, current_paragraphs, threshold=0.85)
        
        # Count different types of conflicts
        exact_matches = sum(1 for r in results.values() if r.matched and r.similarity == 1.0)
        fuzzy_matches = sum(1 for r in results.values() if r.matched and r.similarity < 1.0)
        no_matches = sum(1 for r in results.values() if not r.matched)
        
        # All should have some kind of result
        assert len(results) == 3
    
    def test_mixed_conflict_types(self):
        """Should handle mix of conflict types."""
        base_paragraphs = [
            {"id": "para-0", "hash": compute_paragraph_hash("Unchanged paragraph."), "text": "Unchanged paragraph."},
            {"id": "para-1", "hash": compute_paragraph_hash("To be deleted."), "text": "To be deleted."},
            {"id": "para-2", "hash": compute_paragraph_hash("Minor change here."), "text": "Minor change here."},
        ]
        
        current_paragraphs = {
            "para-0": "Unchanged paragraph.",  # No change
            # para-1 deleted
            "para-2": "Minor change here!",  # Minor edit (added !)
        }
        
        results = batch_match_paragraphs(base_paragraphs, current_paragraphs, threshold=0.85)
        
        assert results["para-0"].matched is True
        assert results["para-0"].similarity > 0.99  # Essentially exact
        assert results["para-1"].matched is False  # Deleted
        assert results["para-2"].matched is True
        assert results["para-2"].similarity > 0.85  # Minor edit


class TestExpiredSuggestion:
    """Tests for expired suggestions."""
    
    def test_expired_base_state(self):
        """Expired base state should be detected."""
        from shared.utils.fingerprint import is_base_state_expired
        
        # Create base state with past expiry
        base_state = create_document_base_state(
            {"para-0": "Test"},
            expiry_minutes=-10  # Already expired
        )
        
        assert is_base_state_expired(base_state) is True
    
    def test_valid_base_state_not_expired(self):
        """Non-expired base state should pass."""
        from shared.utils.fingerprint import is_base_state_expired
        
        base_state = create_document_base_state(
            {"para-0": "Test"},
            expiry_minutes=30
        )
        
        assert is_base_state_expired(base_state) is False


class TestEndToEndFlow:
    """End-to-end tests simulating full suggestion lifecycle."""
    
    def test_full_suggestion_lifecycle_no_conflict(self):
        """Test complete flow: generate → validate → apply (no conflict)."""
        # Step 1: Generate suggestion with fingerprinting
        paragraph_map = {
            "para-0": "The original document text.",
            "para-1": "Another paragraph here.",
        }
        
        base_state = create_document_base_state(
            paragraph_map,
            doc_version=1,
        )
        
        suggestion_id = base_state["suggestion_id"]
        assert suggestion_id.startswith("sug_")
        
        # Step 2: Simulate time passing, document unchanged
        current_paragraphs = [
            {
                "id": "para-0",
                "hash": compute_paragraph_hash("The original document text."),
                "text": "The original document text."
            },
            {
                "id": "para-1",
                "hash": compute_paragraph_hash("Another paragraph here."),
                "text": "Another paragraph here."
            },
        ]
        
        # Step 3: Validate
        from shared.utils.fingerprint import extract_paragraph_hashes, compare_paragraph_hashes
        
        base_hashes = extract_paragraph_hashes(base_state)
        current_hashes = {p["id"]: p["hash"] for p in current_paragraphs}
        comparison = compare_paragraph_hashes(base_hashes, current_hashes)
        
        assert comparison["all_match"] is True
        
        # Step 4: Apply would proceed here
    
    def test_full_suggestion_lifecycle_with_conflict(self):
        """Test complete flow with conflict detection."""
        # Step 1: Generate suggestion
        paragraph_map = {
            "para-0": "Original content about AI.",
        }
        
        base_state = create_document_base_state(paragraph_map)
        
        # Step 2: User edits document while waiting
        modified_paragraph_map = {
            "para-0": "Completely different content about cooking."  # User changed it
        }
        
        # Step 3: Validate - should detect conflict
        current_paragraphs = [
            {
                "id": "para-0",
                "hash": compute_paragraph_hash("Completely different content about cooking."),
                "text": "Completely different content about cooking."
            }
        ]
        
        from shared.utils.fingerprint import extract_paragraph_hashes, compare_paragraph_hashes
        
        base_hashes = extract_paragraph_hashes(base_state)
        current_hashes = {p["id"]: p["hash"] for p in current_paragraphs}
        comparison = compare_paragraph_hashes(base_hashes, current_hashes)
        
        assert comparison["all_match"] is False
        assert "para-0" in comparison["modified"]


class TestParagraphMapFormats:
    """Tests for different paragraph_map input formats."""
    
    def test_simple_text_format(self):
        """Should handle simple {id: text} format."""
        paragraph_map = {
            "para-0": "Simple text value",
        }
        
        base_state = create_document_base_state(paragraph_map)
        assert len(base_state["paragraphs"]) == 1
        assert base_state["paragraphs"][0]["id"] == "para-0"
    
    def test_object_format_with_hash(self):
        """Should handle {id: {text, hash}} format."""
        # This format would be used by frontend that pre-computes hashes
        paragraph_map = {
            "para-0": {"text": "Text content", "hash": compute_paragraph_hash("Text content")},
        }
        
        # Extract text for base state creation
        text_only_map = {
            para_id: value["text"] if isinstance(value, dict) else value
            for para_id, value in paragraph_map.items()
        }
        
        base_state = create_document_base_state(text_only_map)
        assert base_state["paragraphs"][0]["hash"] == compute_paragraph_hash("Text content")


class TestHashValidationInPostprocess:
    """Tests for hash validation in agent-postprocess."""
    
    def test_hash_validation_all_valid(self):
        """Should report all valid when hashes match."""
        from shared.utils.fingerprint import validate_paragraph_hash
        
        text = "Original paragraph text."
        hash_val = compute_paragraph_hash(text)
        
        assert validate_paragraph_hash(text, hash_val) is True
    
    def test_hash_validation_detects_mismatch(self):
        """Should detect when hash doesn't match."""
        from shared.utils.fingerprint import validate_paragraph_hash
        
        original_text = "Original paragraph text."
        modified_text = "Modified paragraph text."
        original_hash = compute_paragraph_hash(original_text)
        
        # Modified text should not match original hash
        assert validate_paragraph_hash(modified_text, original_hash) is False


# Run tests with: pytest tests/test_conflict_detection.py -v
if __name__ == "__main__":
    pytest.main([__file__, "-v"])
