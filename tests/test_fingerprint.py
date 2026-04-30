"""
Unit tests for paragraph fingerprinting utilities.

Tests cover:
- Hash consistency (same text = same hash)
- Normalization (whitespace variants = same hash)
- Hash uniqueness (different text = different hash)
- Edge cases (empty, unicode, very long text)
- Document base state creation
- Hash validation
"""

import pytest
from datetime import datetime, timezone, timedelta

from shared.utils.fingerprint import (
    normalize_for_hash,
    compute_paragraph_hash,
    compute_document_fingerprint,
    validate_paragraph_hash,
    create_paragraph_fingerprint,
    create_paragraph_fingerprints,
    create_document_base_state,
    is_base_state_expired,
    extract_paragraph_hashes,
    compare_paragraph_hashes,
    quick_staleness_check,
    hash_paragraph_map,
    _paragraph_sort_key,
    HASH_LENGTH,
)


class TestNormalizeForHash:
    """Tests for normalize_for_hash function."""
    
    def test_basic_normalization(self):
        """Basic text should be lowercased and trimmed."""
        assert normalize_for_hash("Hello World") == "hello world"
    
    def test_whitespace_collapse(self):
        """Multiple whitespaces should collapse to single space."""
        assert normalize_for_hash("Hello    World") == "hello world"
        assert normalize_for_hash("Hello\t\tWorld") == "hello world"
        assert normalize_for_hash("Hello\n\nWorld") == "hello world"
    
    def test_trim_whitespace(self):
        """Leading and trailing whitespace should be removed."""
        assert normalize_for_hash("  Hello World  ") == "hello world"
        assert normalize_for_hash("\n\nHello World\n\n") == "hello world"
    
    def test_case_insensitive(self):
        """Normalization should be case-insensitive."""
        assert normalize_for_hash("HELLO WORLD") == "hello world"
        assert normalize_for_hash("HeLLo WoRLd") == "hello world"
    
    def test_empty_input(self):
        """Empty or None input should return empty string."""
        assert normalize_for_hash("") == ""
        assert normalize_for_hash(None) == ""
        assert normalize_for_hash("   ") == ""
    
    def test_unicode_normalization(self):
        """Unicode characters should be normalized to NFC form."""
        # café with combining acute accent vs precomposed
        text1 = "cafe\u0301"  # e + combining acute
        text2 = "café"        # precomposed
        assert normalize_for_hash(text1) == normalize_for_hash(text2)
    
    def test_non_string_input(self):
        """Non-string input should be converted to string."""
        assert normalize_for_hash(123) == "123"
        assert normalize_for_hash(12.5) == "12.5"


class TestComputeParagraphHash:
    """Tests for compute_paragraph_hash function."""
    
    def test_hash_length(self):
        """Hash should be exactly HASH_LENGTH characters."""
        hash_result = compute_paragraph_hash("Hello World")
        assert len(hash_result) == HASH_LENGTH
    
    def test_hash_hexadecimal(self):
        """Hash should only contain hexadecimal characters."""
        hash_result = compute_paragraph_hash("Hello World")
        assert all(c in '0123456789abcdef' for c in hash_result)
    
    def test_hash_consistency(self):
        """Same text should always produce same hash."""
        text = "The quick brown fox jumps over the lazy dog."
        hash1 = compute_paragraph_hash(text)
        hash2 = compute_paragraph_hash(text)
        hash3 = compute_paragraph_hash(text)
        assert hash1 == hash2 == hash3
    
    def test_hash_normalization_consistency(self):
        """Semantically equivalent text should have same hash."""
        hash1 = compute_paragraph_hash("Hello World")
        hash2 = compute_paragraph_hash("  Hello   World  ")
        hash3 = compute_paragraph_hash("HELLO WORLD")
        hash4 = compute_paragraph_hash("hello\n\nworld")
        assert hash1 == hash2 == hash3 == hash4
    
    def test_hash_uniqueness(self):
        """Different text should produce different hashes."""
        hash1 = compute_paragraph_hash("Hello World")
        hash2 = compute_paragraph_hash("Hello World!")
        hash3 = compute_paragraph_hash("Goodbye World")
        assert hash1 != hash2
        assert hash1 != hash3
        assert hash2 != hash3
    
    def test_empty_text_hash(self):
        """Empty text should produce consistent hash."""
        hash1 = compute_paragraph_hash("")
        hash2 = compute_paragraph_hash("")
        assert hash1 == hash2
        assert len(hash1) == HASH_LENGTH
    
    def test_long_text_hash(self):
        """Long text should produce valid hash."""
        long_text = "Lorem ipsum dolor sit amet. " * 1000
        hash_result = compute_paragraph_hash(long_text)
        assert len(hash_result) == HASH_LENGTH
    
    def test_special_characters_hash(self):
        """Text with special characters should hash correctly."""
        text = "Hello! @#$%^&*() World 🎉 émoji"
        hash_result = compute_paragraph_hash(text)
        assert len(hash_result) == HASH_LENGTH
    
    def test_include_original_returns_tuple(self):
        """include_original=True should return (hash, normalized) tuple."""
        result = compute_paragraph_hash("  Hello World  ", include_original=True)
        assert isinstance(result, tuple)
        assert len(result) == 2
        hash_val, normalized = result
        assert len(hash_val) == HASH_LENGTH
        assert normalized == "hello world"


class TestComputeDocumentFingerprint:
    """Tests for compute_document_fingerprint function."""
    
    def test_basic_document_fingerprint(self):
        """Should compute fingerprint for document with multiple paragraphs."""
        doc = {"para-0": "First paragraph", "para-1": "Second paragraph"}
        fingerprint = compute_document_fingerprint(doc)
        assert len(fingerprint) == HASH_LENGTH
    
    def test_fingerprint_consistency(self):
        """Same document should produce same fingerprint."""
        doc = {"para-0": "Hello", "para-1": "World"}
        fp1 = compute_document_fingerprint(doc)
        fp2 = compute_document_fingerprint(doc)
        assert fp1 == fp2
    
    def test_fingerprint_order_independence(self):
        """Paragraph order in dict should not affect fingerprint."""
        doc1 = {"para-0": "Hello", "para-1": "World"}
        doc2 = {"para-1": "World", "para-0": "Hello"}
        assert compute_document_fingerprint(doc1) == compute_document_fingerprint(doc2)
    
    def test_fingerprint_changes_with_content(self):
        """Changing any paragraph should change the fingerprint."""
        doc1 = {"para-0": "Hello", "para-1": "World"}
        doc2 = {"para-0": "Hello", "para-1": "World!"}
        assert compute_document_fingerprint(doc1) != compute_document_fingerprint(doc2)
    
    def test_empty_document_fingerprint(self):
        """Empty document should produce valid fingerprint."""
        fingerprint = compute_document_fingerprint({})
        assert len(fingerprint) == HASH_LENGTH


class TestValidateParagraphHash:
    """Tests for validate_paragraph_hash function."""
    
    def test_valid_hash_match(self):
        """Should return True for matching hash."""
        text = "Hello World"
        hash_val = compute_paragraph_hash(text)
        assert validate_paragraph_hash(text, hash_val) is True
    
    def test_valid_hash_with_normalization(self):
        """Should match even with whitespace differences."""
        text_original = "Hello World"
        text_variant = "  HELLO   WORLD  "
        hash_val = compute_paragraph_hash(text_original)
        assert validate_paragraph_hash(text_variant, hash_val) is True
    
    def test_invalid_hash_mismatch(self):
        """Should return False for non-matching hash."""
        text = "Hello World"
        wrong_hash = "0000000000000000"
        assert validate_paragraph_hash(text, wrong_hash) is False
    
    def test_empty_expected_hash(self):
        """Should return False for empty expected hash."""
        assert validate_paragraph_hash("Hello", "") is False
        assert validate_paragraph_hash("Hello", None) is False


class TestCreateParagraphFingerprint:
    """Tests for create_paragraph_fingerprint function."""
    
    def test_basic_fingerprint(self):
        """Should create fingerprint with all fields."""
        result = create_paragraph_fingerprint("para-0", "Hello World")
        assert result["id"] == "para-0"
        assert len(result["hash"]) == HASH_LENGTH
        assert result["text"] == "Hello World"
        assert result["char_count"] == 11
    
    def test_fingerprint_without_text(self):
        """Should exclude text when include_text=False."""
        result = create_paragraph_fingerprint("para-0", "Hello World", include_text=False)
        assert "text" not in result
        assert "hash" in result
    
    def test_empty_text_fingerprint(self):
        """Should handle empty text."""
        result = create_paragraph_fingerprint("para-0", "")
        assert result["char_count"] == 0


class TestCreateDocumentBaseState:
    """Tests for create_document_base_state function."""
    
    def test_basic_base_state(self):
        """Should create complete base state."""
        paragraph_map = {"para-0": "Hello", "para-1": "World"}
        result = create_document_base_state(paragraph_map)
        
        assert "suggestion_id" in result
        assert result["suggestion_id"].startswith("sug_")
        assert result["doc_version"] == 1
        assert len(result["doc_fingerprint"]) == HASH_LENGTH
        assert len(result["paragraphs"]) == 2
        assert result["paragraph_count"] == 2
        assert "generated_at" in result
        assert "expires_at" in result
    
    def test_custom_suggestion_id(self):
        """Should use provided suggestion_id."""
        result = create_document_base_state(
            {"para-0": "Test"},
            suggestion_id="custom_sug_123"
        )
        assert result["suggestion_id"] == "custom_sug_123"
    
    def test_custom_doc_version(self):
        """Should use provided doc_version."""
        result = create_document_base_state({"para-0": "Test"}, doc_version=5)
        assert result["doc_version"] == 5
    
    def test_expiry_calculation(self):
        """Should set correct expiry time."""
        result = create_document_base_state({"para-0": "Test"}, expiry_minutes=60)
        generated = datetime.fromisoformat(result["generated_at"].replace('Z', '+00:00'))
        expires = datetime.fromisoformat(result["expires_at"].replace('Z', '+00:00'))
        delta = expires - generated
        assert 59 <= delta.total_seconds() / 60 <= 61  # Allow small variance


class TestIsBaseStateExpired:
    """Tests for is_base_state_expired function."""
    
    def test_not_expired(self):
        """Should return False for non-expired state."""
        future = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
        state = {"expires_at": future}
        assert is_base_state_expired(state) is False
    
    def test_expired(self):
        """Should return True for expired state."""
        past = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
        state = {"expires_at": past}
        assert is_base_state_expired(state) is True
    
    def test_missing_expiry(self):
        """Should return True when expires_at is missing."""
        assert is_base_state_expired({}) is True
    
    def test_invalid_expiry_format(self):
        """Should return True for invalid date format."""
        state = {"expires_at": "invalid-date"}
        assert is_base_state_expired(state) is True


class TestCompareParagraphHashes:
    """Tests for compare_paragraph_hashes function."""
    
    def test_all_match(self):
        """Should identify when all hashes match."""
        base = {"para-0": "abc123", "para-1": "def456"}
        current = {"para-0": "abc123", "para-1": "def456"}
        result = compare_paragraph_hashes(base, current)
        assert result["all_match"] is True
        assert result["matched"] == ["para-0", "para-1"]
        assert result["modified"] == []
        assert result["deleted"] == []
        assert result["added"] == []
    
    def test_modified_paragraph(self):
        """Should detect modified paragraphs."""
        base = {"para-0": "abc123", "para-1": "def456"}
        current = {"para-0": "abc123", "para-1": "xyz789"}  # para-1 modified
        result = compare_paragraph_hashes(base, current)
        assert result["all_match"] is False
        assert "para-0" in result["matched"]
        assert "para-1" in result["modified"]
    
    def test_deleted_paragraph(self):
        """Should detect deleted paragraphs."""
        base = {"para-0": "abc123", "para-1": "def456"}
        current = {"para-0": "abc123"}  # para-1 deleted
        result = compare_paragraph_hashes(base, current)
        assert result["all_match"] is False
        assert "para-1" in result["deleted"]
    
    def test_added_paragraph(self):
        """Should detect added paragraphs."""
        base = {"para-0": "abc123"}
        current = {"para-0": "abc123", "para-1": "def456"}  # para-1 added
        result = compare_paragraph_hashes(base, current)
        assert result["all_match"] is False
        assert "para-1" in result["added"]


class TestQuickStalenessCheck:
    """Tests for quick_staleness_check function."""
    
    def test_not_stale(self):
        """Should detect non-stale document."""
        paragraph_map = {"para-0": "Hello", "para-1": "World"}
        base_state = create_document_base_state(paragraph_map)
        result = quick_staleness_check(base_state, paragraph_map)
        assert result["is_stale"] is False
        assert result["reason"] is None
    
    def test_stale_expired(self):
        """Should detect expired base state."""
        paragraph_map = {"para-0": "Hello"}
        base_state = create_document_base_state(paragraph_map, expiry_minutes=-10)
        result = quick_staleness_check(base_state, paragraph_map)
        assert result["is_stale"] is True
        assert result["reason"] == "expired"
    
    def test_stale_paragraph_count_changed(self):
        """Should detect paragraph count change."""
        base_state = create_document_base_state({"para-0": "Hello", "para-1": "World"})
        current = {"para-0": "Hello"}  # One paragraph removed
        result = quick_staleness_check(base_state, current)
        assert result["is_stale"] is True
        assert result["reason"] == "paragraph_count_changed"
    
    def test_stale_content_changed(self):
        """Should detect content change."""
        base_state = create_document_base_state({"para-0": "Hello"})
        current = {"para-0": "Hello World"}  # Content modified
        result = quick_staleness_check(base_state, current)
        assert result["is_stale"] is True
        assert result["reason"] == "doc_changed"


class TestHashParagraphMap:
    """Tests for hash_paragraph_map function."""
    
    def test_basic_hash_map(self):
        """Should add hashes to paragraph map."""
        paragraph_map = {"para-0": "Hello", "para-1": "World"}
        result = hash_paragraph_map(paragraph_map)
        
        assert "para-0" in result
        assert "para-1" in result
        assert result["para-0"]["text"] == "Hello"
        assert len(result["para-0"]["hash"]) == HASH_LENGTH
        assert result["para-1"]["text"] == "World"
        assert len(result["para-1"]["hash"]) == HASH_LENGTH


class TestParagraphSortKey:
    """Tests for _paragraph_sort_key helper."""
    
    def test_standard_ids(self):
        """Should sort standard IDs correctly."""
        ids = ["para-10", "para-2", "para-1", "list-0"]
        sorted_ids = sorted(ids, key=_paragraph_sort_key)
        assert sorted_ids == ["list-0", "para-1", "para-2", "para-10"]
    
    def test_mixed_types(self):
        """Should sort by type first, then number."""
        ids = ["para-1", "list-2", "para-0", "list-1"]
        sorted_ids = sorted(ids, key=_paragraph_sort_key)
        assert sorted_ids == ["list-1", "list-2", "para-0", "para-1"]


# Run tests with: pytest tests/test_fingerprint.py -v
if __name__ == "__main__":
    pytest.main([__file__, "-v"])
