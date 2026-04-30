"""
Unit tests for fuzzy paragraph matching engine.

Tests cover:
- Exact hash matches
- High similarity matches (85-99%)
- Low similarity scenarios (<50%)
- Paragraph deleted scenarios
- Paragraph moved scenarios
- Combined signal matching
- Batch matching
"""

import pytest
from shared.utils.fuzzy_matcher import (
    FuzzyMatcher,
    FuzzyMatchResult,
    CandidateParagraph,
    MatchStrategy,
    calculate_similarity,
    find_best_match,
    batch_match_paragraphs,
    get_conflict_type_from_match,
)
from shared.utils.fingerprint import compute_paragraph_hash


class TestCalculateSimilarity:
    """Tests for calculate_similarity function."""
    
    def test_identical_texts(self):
        """Identical texts should have similarity of 1.0."""
        assert calculate_similarity("hello world", "hello world") == 1.0
    
    def test_completely_different(self):
        """Completely different texts should have low similarity."""
        sim = calculate_similarity("hello world", "xyz abc 123")
        assert sim < 0.3
    
    def test_partial_similarity(self):
        """Partially similar texts should have intermediate similarity."""
        sim = calculate_similarity("hello world", "hello universe")
        assert 0.3 < sim < 0.8
    
    def test_empty_texts(self):
        """Two empty texts should have similarity of 1.0."""
        assert calculate_similarity("", "") == 1.0
    
    def test_one_empty_text(self):
        """One empty text should have similarity of 0.0."""
        assert calculate_similarity("hello", "") == 0.0
        assert calculate_similarity("", "hello") == 0.0
    
    def test_minor_differences(self):
        """Minor differences should have high similarity."""
        sim = calculate_similarity(
            "the quick brown fox jumps over the lazy dog",
            "the quick brown fox jumps over the lazy cat"  # dog -> cat
        )
        assert sim > 0.9


class TestFuzzyMatcherExactHash:
    """Tests for exact hash matching strategy."""
    
    def test_exact_hash_match(self):
        """Should find exact hash match with confidence 1.0."""
        matcher = FuzzyMatcher()
        target_text = "Hello World"
        target_hash = compute_paragraph_hash(target_text)
        
        candidates = [
            CandidateParagraph(
                id="para-0",
                text="Different text",
                hash=compute_paragraph_hash("Different text"),
                position=0
            ),
            CandidateParagraph(
                id="para-1",
                text="Hello World",
                hash=target_hash,
                position=1
            ),
        ]
        
        result = matcher.find_match(
            target_id="original",
            target_text=target_text,
            target_hash=target_hash,
            candidates=candidates
        )
        
        assert result.matched is True
        assert result.matched_id == "para-1"
        assert result.confidence == 1.0
        assert result.strategy == MatchStrategy.EXACT_HASH
    
    def test_no_exact_hash_match(self):
        """Should not match when no exact hash exists."""
        matcher = FuzzyMatcher(similarity_threshold=0.99)  # Very high threshold
        target_text = "Hello World"
        target_hash = compute_paragraph_hash(target_text)
        
        candidates = [
            CandidateParagraph(
                id="para-0",
                text="Completely different paragraph with no similarity whatsoever",
                hash=compute_paragraph_hash("Completely different paragraph with no similarity whatsoever"),
                position=0
            ),
        ]
        
        result = matcher.find_match(
            target_id="original",
            target_text=target_text,
            target_hash=target_hash,
            candidates=candidates
        )
        
        # With no similarity, should not match
        assert result.matched is False or result.confidence < 0.5


class TestFuzzyMatcherHighSimilarity:
    """Tests for high similarity matching strategy."""
    
    def test_high_similarity_match(self):
        """Should match with high similarity (>85%)."""
        matcher = FuzzyMatcher(similarity_threshold=0.85)
        
        target_text = "The quick brown fox jumps over the lazy dog."
        target_hash = compute_paragraph_hash(target_text)
        
        # Slightly modified text (should be >85% similar)
        modified_text = "The quick brown fox jumps over the lazy cat."
        
        candidates = [
            CandidateParagraph(
                id="para-0",
                text=modified_text,
                hash=compute_paragraph_hash(modified_text),
                position=0
            ),
        ]
        
        result = matcher.find_match(
            target_id="original",
            target_text=target_text,
            target_hash=target_hash,
            candidates=candidates
        )
        
        assert result.matched is True
        assert result.matched_id == "para-0"
        assert result.similarity > 0.85
        assert result.strategy == MatchStrategy.HIGH_SIMILARITY
    
    def test_selects_best_similarity(self):
        """Should select candidate with highest similarity."""
        matcher = FuzzyMatcher()
        
        target_text = "Hello beautiful world"
        target_hash = compute_paragraph_hash(target_text)
        
        candidates = [
            CandidateParagraph(
                id="para-0",
                text="Hello world",  # Less similar
                hash=compute_paragraph_hash("Hello world"),
                position=0
            ),
            CandidateParagraph(
                id="para-1",
                text="Hello beautiful universe",  # More similar
                hash=compute_paragraph_hash("Hello beautiful universe"),
                position=1
            ),
        ]
        
        result = matcher.find_match(
            target_id="original",
            target_text=target_text,
            target_hash=target_hash,
            candidates=candidates
        )
        
        assert result.matched is True
        # Should pick the more similar one
        assert result.matched_id == "para-1"


class TestFuzzyMatcherLowSimilarity:
    """Tests for low similarity scenarios."""
    
    def test_below_threshold_no_match(self):
        """Should not match when similarity is below minimum threshold."""
        matcher = FuzzyMatcher(similarity_threshold=0.85, min_similarity=0.50)
        
        target_text = "The quick brown fox"
        target_hash = compute_paragraph_hash(target_text)
        
        # Completely different text
        candidates = [
            CandidateParagraph(
                id="para-0",
                text="Lorem ipsum dolor sit amet consectetur adipiscing elit",
                hash=compute_paragraph_hash("Lorem ipsum dolor sit amet consectetur adipiscing elit"),
                position=0
            ),
        ]
        
        result = matcher.find_match(
            target_id="original",
            target_text=target_text,
            target_hash=target_hash,
            candidates=candidates
        )
        
        # Should not match with very low similarity
        assert result.matched is False or result.confidence < 0.5
    
    def test_content_replaced_detection(self):
        """Should detect when content is completely replaced."""
        target_text = "This is the original paragraph about cats."
        modified_text = "Completely new content about programming languages."
        
        sim = calculate_similarity(target_text.lower(), modified_text.lower())
        assert sim < 0.5  # Should be very different


class TestFuzzyMatcherPositional:
    """Tests for positional fallback matching."""
    
    def test_positional_match(self):
        """Should use positional match when other strategies fail."""
        matcher = FuzzyMatcher(
            similarity_threshold=0.95,  # Very high to force positional
            min_similarity=0.50,
            position_tolerance=2
        )
        
        target_text = "Hello World"
        target_hash = compute_paragraph_hash(target_text)
        
        # Moderately similar text at expected position
        candidates = [
            CandidateParagraph(
                id="para-0",
                text="Something completely different",
                hash=compute_paragraph_hash("Something completely different"),
                position=0
            ),
            CandidateParagraph(
                id="para-1",
                text="Hello Universe",  # ~60% similar
                hash=compute_paragraph_hash("Hello Universe"),
                position=1
            ),
        ]
        
        result = matcher.find_match(
            target_id="original",
            target_text=target_text,
            target_hash=target_hash,
            candidates=candidates,
            expected_position=1  # Expect at position 1
        )
        
        assert result.matched is True
        assert result.matched_id == "para-1"
    
    def test_position_out_of_tolerance(self):
        """Should not match when position is outside tolerance."""
        matcher = FuzzyMatcher(
            similarity_threshold=0.99,  # Very high
            min_similarity=0.60,
            position_tolerance=1  # Only ±1 position
        )
        
        target_text = "Hello World"
        target_hash = compute_paragraph_hash(target_text)
        
        candidates = [
            CandidateParagraph(
                id="para-5",
                text="Hello Universe",
                hash=compute_paragraph_hash("Hello Universe"),
                position=5  # Far from expected position 0
            ),
        ]
        
        result = matcher.find_match(
            target_id="original",
            target_text=target_text,
            target_hash=target_hash,
            candidates=candidates,
            expected_position=0
        )
        
        # Should not match due to position being out of tolerance
        assert result.matched is False or result.strategy != MatchStrategy.POSITIONAL


class TestFuzzyMatcherParagraphDeleted:
    """Tests for paragraph deleted scenarios."""
    
    def test_no_candidates_deleted(self):
        """Should report no match when no candidates available."""
        matcher = FuzzyMatcher()
        
        result = matcher.find_match(
            target_id="para-0",
            target_text="Hello World",
            target_hash=compute_paragraph_hash("Hello World"),
            candidates=[]
        )
        
        assert result.matched is False
        assert result.strategy == MatchStrategy.NO_MATCH
        assert len(result.warnings) > 0
    
    def test_no_similar_paragraph_found(self):
        """Should report no match when target paragraph was deleted."""
        matcher = FuzzyMatcher(similarity_threshold=0.85, min_similarity=0.70)
        
        target_text = "This specific paragraph about technology trends in 2024."
        target_hash = compute_paragraph_hash(target_text)
        
        # Candidates don't include anything similar
        candidates = [
            CandidateParagraph(
                id="para-0",
                text="Introduction to cooking recipes.",
                hash=compute_paragraph_hash("Introduction to cooking recipes."),
                position=0
            ),
            CandidateParagraph(
                id="para-1",
                text="Chapter on gardening basics.",
                hash=compute_paragraph_hash("Chapter on gardening basics."),
                position=1
            ),
        ]
        
        result = matcher.find_match(
            target_id="original",
            target_text=target_text,
            target_hash=target_hash,
            candidates=candidates
        )
        
        # Should not find a match since paragraph was "deleted"
        assert result.matched is False or result.confidence < 0.5


class TestFuzzyMatcherParagraphMoved:
    """Tests for paragraph moved scenarios."""
    
    def test_paragraph_moved_detected(self):
        """Should detect when paragraph moved to different position."""
        matcher = FuzzyMatcher()
        
        target_text = "This is the moved paragraph content."
        target_hash = compute_paragraph_hash(target_text)
        
        candidates = [
            CandidateParagraph(
                id="para-0",
                text="First paragraph",
                hash=compute_paragraph_hash("First paragraph"),
                position=0
            ),
            CandidateParagraph(
                id="para-5",  # Paragraph moved from position 1 to 5
                text="This is the moved paragraph content.",
                hash=target_hash,  # Exact match
                position=5
            ),
        ]
        
        result = matcher.find_match(
            target_id="para-1",  # Original was at para-1
            target_text=target_text,
            target_hash=target_hash,
            candidates=candidates,
            expected_position=1
        )
        
        assert result.matched is True
        assert result.matched_id == "para-5"  # Found at new position
        assert result.strategy == MatchStrategy.EXACT_HASH


class TestFindBestMatch:
    """Tests for find_best_match convenience function."""
    
    def test_basic_usage(self):
        """Should find best match from dictionary of candidates."""
        target_text = "Hello World"
        target_hash = compute_paragraph_hash(target_text)
        
        candidates = {
            "para-0": "Different text",
            "para-1": "Hello World",
            "para-2": "Another paragraph",
        }
        
        result = find_best_match(
            target_text=target_text,
            target_hash=target_hash,
            candidates=candidates
        )
        
        assert result.matched is True
        assert result.matched_id == "para-1"


class TestBatchMatchParagraphs:
    """Tests for batch_match_paragraphs function."""
    
    def test_batch_matching(self):
        """Should match multiple paragraphs efficiently."""
        base_paragraphs = [
            {"id": "para-0", "hash": compute_paragraph_hash("First paragraph"), "text": "First paragraph"},
            {"id": "para-1", "hash": compute_paragraph_hash("Second paragraph"), "text": "Second paragraph"},
        ]
        
        current_paragraphs = {
            "para-0": "First paragraph",  # Unchanged
            "para-1": "Second paragraph modified",  # Modified
            "para-2": "New third paragraph",  # New
        }
        
        results = batch_match_paragraphs(base_paragraphs, current_paragraphs)
        
        assert "para-0" in results
        assert "para-1" in results
        assert results["para-0"].matched is True
        assert results["para-0"].strategy == MatchStrategy.EXACT_HASH
    
    def test_avoids_duplicate_matches(self):
        """Should not match same candidate to multiple base paragraphs."""
        base_paragraphs = [
            {"id": "para-0", "hash": compute_paragraph_hash("Hello"), "text": "Hello"},
            {"id": "para-1", "hash": compute_paragraph_hash("Hello"), "text": "Hello"},  # Same content
        ]
        
        current_paragraphs = {
            "para-0": "Hello",  # Only one "Hello" paragraph
        }
        
        results = batch_match_paragraphs(base_paragraphs, current_paragraphs)
        
        # First should match
        assert results["para-0"].matched is True
        # Second should not match (candidate already used)
        assert results["para-1"].matched is False


class TestGetConflictTypeFromMatch:
    """Tests for get_conflict_type_from_match function."""
    
    def test_no_conflict_exact_match(self):
        """Should return NONE for exact hash match."""
        result = FuzzyMatchResult(
            matched=True,
            matched_id="para-0",
            strategy=MatchStrategy.EXACT_HASH,
            similarity=1.0,
            confidence=1.0
        )
        
        conflict_type = get_conflict_type_from_match(result, "para-0")
        assert conflict_type == "none"
    
    def test_minor_edit_conflict(self):
        """Should return MINOR_EDIT for high similarity match."""
        result = FuzzyMatchResult(
            matched=True,
            matched_id="para-0",
            strategy=MatchStrategy.HIGH_SIMILARITY,
            similarity=0.90,
            confidence=0.90
        )
        
        conflict_type = get_conflict_type_from_match(result, "para-0")
        assert conflict_type == "minor_edit"
    
    def test_major_edit_conflict(self):
        """Should return MAJOR_EDIT for moderate similarity."""
        result = FuzzyMatchResult(
            matched=True,
            matched_id="para-0",
            strategy=MatchStrategy.HIGH_SIMILARITY,
            similarity=0.65,
            confidence=0.65
        )
        
        conflict_type = get_conflict_type_from_match(result, "para-0")
        assert conflict_type == "major_edit"
    
    def test_deleted_conflict(self):
        """Should return PARAGRAPH_DELETED when no match found."""
        result = FuzzyMatchResult(
            matched=False,
            strategy=MatchStrategy.NO_MATCH
        )
        
        conflict_type = get_conflict_type_from_match(result, "para-0")
        assert conflict_type == "deleted"
    
    def test_moved_conflict(self):
        """Should return PARAGRAPH_MOVED when matched to different ID."""
        result = FuzzyMatchResult(
            matched=True,
            matched_id="para-5",  # Different from original
            strategy=MatchStrategy.HIGH_SIMILARITY,
            similarity=0.95,
            confidence=0.95
        )
        
        conflict_type = get_conflict_type_from_match(result, "para-0")  # Original was para-0
        assert conflict_type == "moved"


class TestMatcherWithRealWorldScenarios:
    """Tests with realistic paragraph editing scenarios."""
    
    def test_typo_correction(self):
        """Should match when only typo is fixed."""
        matcher = FuzzyMatcher()
        
        original = "The qucik brown fox jumps over the lazy dog."
        corrected = "The quick brown fox jumps over the lazy dog."
        
        candidates = [
            CandidateParagraph(
                id="para-0",
                text=corrected,
                hash=compute_paragraph_hash(corrected),
                position=0
            )
        ]
        
        result = matcher.find_match(
            target_id="para-0",
            target_text=original,
            target_hash=compute_paragraph_hash(original),
            candidates=candidates
        )
        
        assert result.matched is True
        assert result.similarity > 0.95
    
    def test_sentence_added(self):
        """Should detect major edit when significant text is added.
        
        When a paragraph doubles in size, similarity drops significantly.
        This is expected behavior - we want to flag major additions.
        """
        matcher = FuzzyMatcher()

        original = "This is the first sentence."
        expanded = "This is the first sentence. Here is a second sentence added."

        candidates = [
            CandidateParagraph(
                id="para-0",
                text=expanded,
                hash=compute_paragraph_hash(expanded),
                position=0
            )
        ]

        result = matcher.find_match(
            target_id="para-0",
            target_text=original,
            target_hash=compute_paragraph_hash(original),
            candidates=candidates
        )

        # Doubling paragraph length is a major change, correctly flagged as no match
        assert result.matched is False
        assert result.similarity < 0.5  # ~45% similarity when text doubles
    
    def test_minor_sentence_addition(self):
        """Should match when small addition keeps similarity high."""
        matcher = FuzzyMatcher()

        # Longer original with small addition keeps similarity > 50%
        original = "This is a longer paragraph with multiple sentences. It has more content to work with."
        expanded = "This is a longer paragraph with multiple sentences. It has more content to work with. Added one sentence."

        candidates = [
            CandidateParagraph(
                id="para-0",
                text=expanded,
                hash=compute_paragraph_hash(expanded),
                position=0
            )
        ]

        result = matcher.find_match(
            target_id="para-0",
            target_text=original,
            target_hash=compute_paragraph_hash(original),
            candidates=candidates
        )

        assert result.matched is True
        assert result.similarity > 0.7  # Longer text + small addition = higher similarity
    
    def test_formatting_change(self):
        """Should match when only formatting/whitespace changes."""
        matcher = FuzzyMatcher()
        
        original = "Hello World"
        formatted = "  Hello    World  "  # Extra whitespace
        
        # Note: After normalization, these should be identical
        assert compute_paragraph_hash(original) == compute_paragraph_hash(formatted)
        
        candidates = [
            CandidateParagraph(
                id="para-0",
                text=formatted,
                hash=compute_paragraph_hash(formatted),
                position=0
            )
        ]
        
        result = matcher.find_match(
            target_id="para-0",
            target_text=original,
            target_hash=compute_paragraph_hash(original),
            candidates=candidates
        )
        
        assert result.matched is True
        assert result.strategy == MatchStrategy.EXACT_HASH  # Should be exact after normalization


# ============================================================================
# TESTS FOR ENHANCED SIMILARITY ALGORITHMS
# ============================================================================

class TestLevenshteinDistance:
    """Tests for Levenshtein distance algorithm."""
    
    def test_identical_strings(self):
        """Identical strings should have distance 0."""
        from shared.utils.fuzzy_matcher import levenshtein_distance
        assert levenshtein_distance("hello", "hello") == 0
    
    def test_empty_strings(self):
        """Empty string comparisons."""
        from shared.utils.fuzzy_matcher import levenshtein_distance
        assert levenshtein_distance("", "") == 0
        assert levenshtein_distance("abc", "") == 3
        assert levenshtein_distance("", "xyz") == 3
    
    def test_single_insertion(self):
        """Single character insertion."""
        from shared.utils.fuzzy_matcher import levenshtein_distance
        assert levenshtein_distance("cat", "cats") == 1
        assert levenshtein_distance("hello", "helloo") == 1
    
    def test_single_deletion(self):
        """Single character deletion."""
        from shared.utils.fuzzy_matcher import levenshtein_distance
        assert levenshtein_distance("cats", "cat") == 1
        assert levenshtein_distance("hello", "helo") == 1
    
    def test_single_substitution(self):
        """Single character substitution."""
        from shared.utils.fuzzy_matcher import levenshtein_distance
        assert levenshtein_distance("cat", "bat") == 1
        assert levenshtein_distance("hello", "hallo") == 1
    
    def test_multiple_edits(self):
        """Multiple edits required."""
        from shared.utils.fuzzy_matcher import levenshtein_distance
        # "kitten" -> "sitting": k->s, e->i, +g = 3 edits
        assert levenshtein_distance("kitten", "sitting") == 3
    
    def test_completely_different(self):
        """Completely different strings."""
        from shared.utils.fuzzy_matcher import levenshtein_distance
        assert levenshtein_distance("abc", "xyz") == 3


class TestLevenshteinSimilarity:
    """Tests for normalized Levenshtein similarity."""
    
    def test_identical_strings(self):
        """Identical strings should have similarity 1.0."""
        from shared.utils.fuzzy_matcher import levenshtein_similarity
        assert levenshtein_similarity("hello", "hello") == 1.0
    
    def test_empty_strings(self):
        """Empty string comparisons."""
        from shared.utils.fuzzy_matcher import levenshtein_similarity
        assert levenshtein_similarity("", "") == 1.0
        assert levenshtein_similarity("abc", "") == 0.0
    
    def test_high_similarity(self):
        """Similar strings should have high similarity."""
        from shared.utils.fuzzy_matcher import levenshtein_similarity
        # "hello" vs "hallo" - 1 edit in 5 chars = 0.8 similarity
        sim = levenshtein_similarity("hello", "hallo")
        assert sim == 0.8
    
    def test_low_similarity(self):
        """Different strings should have low similarity."""
        from shared.utils.fuzzy_matcher import levenshtein_similarity
        sim = levenshtein_similarity("abc", "xyz")
        assert sim == 0.0  # 3 edits in 3 chars


class TestJaroSimilarity:
    """Tests for Jaro similarity algorithm."""
    
    def test_identical_strings(self):
        """Identical strings should have similarity 1.0."""
        from shared.utils.fuzzy_matcher import jaro_similarity
        assert jaro_similarity("hello", "hello") == 1.0
    
    def test_empty_strings(self):
        """Empty string comparisons."""
        from shared.utils.fuzzy_matcher import jaro_similarity
        assert jaro_similarity("", "") == 1.0
        assert jaro_similarity("abc", "") == 0.0
    
    def test_similar_strings(self):
        """Similar strings should have high Jaro similarity."""
        from shared.utils.fuzzy_matcher import jaro_similarity
        # "MARTHA" vs "MARHTA" - classic Jaro example
        sim = jaro_similarity("MARTHA", "MARHTA")
        assert sim > 0.9
    
    def test_different_strings(self):
        """Different strings should have lower similarity."""
        from shared.utils.fuzzy_matcher import jaro_similarity
        sim = jaro_similarity("hello", "world")
        assert sim < 0.5


class TestJaroWinklerSimilarity:
    """Tests for Jaro-Winkler similarity algorithm."""
    
    def test_identical_strings(self):
        """Identical strings should have similarity 1.0."""
        from shared.utils.fuzzy_matcher import jaro_winkler_similarity
        assert jaro_winkler_similarity("hello", "hello") == 1.0
    
    def test_common_prefix_boost(self):
        """Strings with common prefix should get boosted similarity."""
        from shared.utils.fuzzy_matcher import jaro_similarity, jaro_winkler_similarity
        
        s1, s2 = "MARTHA", "MARHTA"
        jaro = jaro_similarity(s1, s2)
        jaro_winkler = jaro_winkler_similarity(s1, s2)
        
        # Jaro-Winkler should be >= Jaro due to prefix boost
        assert jaro_winkler >= jaro
    
    def test_different_prefix(self):
        """Strings with different prefix get minimal boost."""
        from shared.utils.fuzzy_matcher import jaro_similarity, jaro_winkler_similarity
        
        s1, s2 = "hello", "world"  # No common prefix
        jaro = jaro_similarity(s1, s2)
        jaro_winkler = jaro_winkler_similarity(s1, s2)
        
        # With no common prefix, they should be very close
        assert abs(jaro_winkler - jaro) < 0.01
    
    def test_prefix_weight_limit(self):
        """Prefix weight should be capped at 0.25."""
        from shared.utils.fuzzy_matcher import jaro_winkler_similarity
        # Even with high prefix_weight, result should be valid (0.0-1.0)
        sim = jaro_winkler_similarity("hello", "hallo", prefix_weight=0.5)
        assert 0.0 <= sim <= 1.0


class TestEnhancedSimilarity:
    """Tests for hybrid enhanced similarity."""
    
    def test_identical_texts(self):
        """Identical texts should have similarity 1.0."""
        from shared.utils.fuzzy_matcher import calculate_similarity_enhanced
        assert calculate_similarity_enhanced("hello world", "hello world") == 1.0
    
    def test_empty_texts(self):
        """Empty text comparisons."""
        from shared.utils.fuzzy_matcher import calculate_similarity_enhanced
        assert calculate_similarity_enhanced("", "") == 1.0
        assert calculate_similarity_enhanced("abc", "") == 0.0
    
    def test_typo_detection(self):
        """Should detect typos with high similarity."""
        from shared.utils.fuzzy_matcher import calculate_similarity_enhanced
        # Single typo should have high similarity
        sim = calculate_similarity_enhanced(
            "the quick brown fox",
            "the quikc brown fox"  # typo: quick -> quikc
        )
        assert sim > 0.9
    
    def test_hybrid_is_balanced(self):
        """Hybrid should give balanced results."""
        from shared.utils.fuzzy_matcher import (
            calculate_similarity_enhanced,
            levenshtein_similarity,
            jaro_winkler_similarity
        )
        import difflib
        
        s1 = "hello world"
        s2 = "hallo world"
        
        difflib_sim = difflib.SequenceMatcher(None, s1, s2).ratio()
        lev_sim = levenshtein_similarity(s1, s2)
        jw_sim = jaro_winkler_similarity(s1, s2)
        hybrid_sim = calculate_similarity_enhanced(s1, s2)
        
        # Hybrid should be somewhere in between individual scores
        min_sim = min(difflib_sim, lev_sim, jw_sim)
        max_sim = max(difflib_sim, lev_sim, jw_sim)
        
        assert min_sim <= hybrid_sim <= max_sim
    
    def test_custom_weights(self):
        """Should accept custom weights."""
        from shared.utils.fuzzy_matcher import calculate_similarity_enhanced
        
        # All weight on difflib
        sim1 = calculate_similarity_enhanced(
            "hello", "hallo",
            weights={'difflib': 1.0, 'levenshtein': 0.0, 'jaro_winkler': 0.0}
        )
        
        # All weight on levenshtein
        sim2 = calculate_similarity_enhanced(
            "hello", "hallo",
            weights={'difflib': 0.0, 'levenshtein': 1.0, 'jaro_winkler': 0.0}
        )
        
        # They can be different
        # Just verify both are valid
        assert 0.0 <= sim1 <= 1.0
        assert 0.0 <= sim2 <= 1.0


class TestCalculateSimilarityBackwardsCompatibility:
    """Ensure calculate_similarity still works after enhancement."""
    
    def test_identical_still_works(self):
        """Identical texts should still return 1.0."""
        assert calculate_similarity("hello", "hello") == 1.0
    
    def test_empty_still_works(self):
        """Empty comparisons should still work."""
        assert calculate_similarity("", "") == 1.0
        assert calculate_similarity("abc", "") == 0.0
    
    def test_fuzzy_matcher_still_works(self):
        """FuzzyMatcher should still work with enhanced similarity."""
        matcher = FuzzyMatcher()
        
        target_text = "The quick brown fox"
        target_hash = compute_paragraph_hash(target_text)
        
        candidates = [
            CandidateParagraph(
                id="para-0",
                text="The quick brown dog",  # Similar
                hash=compute_paragraph_hash("The quick brown dog"),
                position=0
            )
        ]
        
        result = matcher.find_match(
            target_id="para-0",
            target_text=target_text,
            target_hash=target_hash,
            candidates=candidates
        )
        
        # Should find a match with high similarity
        assert result.matched is True
        assert result.similarity > 0.8


# Run tests with: pytest tests/test_fuzzy_matcher.py -v
if __name__ == "__main__":
    pytest.main([__file__, "-v"])
