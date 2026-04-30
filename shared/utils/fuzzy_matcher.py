"""
Fuzzy paragraph matching engine for conflict resolution.

This module provides algorithms to find matching paragraphs when exact hash
comparison fails. Used during suggestion application to locate paragraphs
that may have been slightly modified or moved.

Matching Strategies (in order of preference):
1. Exact hash match - fastest, 100% confidence
2. High similarity match - difflib ratio > threshold
3. Prefix/suffix anchor match - beginning or end matches
4. Positional fallback - same position ± tolerance

Usage:
    from shared.utils.fuzzy_matcher import (
        FuzzyMatcher,
        find_best_match,
        calculate_similarity,
        FuzzyMatchResult,
    )
    
    matcher = FuzzyMatcher(threshold=0.85)
    result = matcher.find_match(target_text, candidates)
"""

import difflib
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
from enum import Enum
import logging

from shared.utils.fingerprint import (
    compute_paragraph_hash,
    normalize_for_hash,
    _paragraph_sort_key,
)

logger = logging.getLogger(__name__)


class MatchStrategy(str, Enum):
    """Strategy used to find a matching paragraph."""
    
    EXACT_HASH = "exact_hash"
    """Exact hash match - 100% confidence."""
    
    HIGH_SIMILARITY = "high_similarity"
    """Text similarity above threshold (typically >85%)."""
    
    PREFIX_ANCHOR = "prefix_anchor"
    """Matching prefix with high overlap."""
    
    SUFFIX_ANCHOR = "suffix_anchor"
    """Matching suffix with high overlap."""
    
    POSITIONAL = "positional"
    """Paragraph at expected position (fallback)."""
    
    COMBINED_SIGNALS = "combined_signals"
    """Multiple weak signals combined."""
    
    NO_MATCH = "no_match"
    """No suitable match found."""


@dataclass
class FuzzyMatchResult:
    """Result of a fuzzy paragraph matching operation."""
    
    matched: bool
    """Whether a match was found."""
    
    matched_id: Optional[str] = None
    """ID of the matched paragraph, if found."""
    
    confidence: float = 0.0
    """Confidence in the match (0.0 to 1.0)."""
    
    similarity: float = 0.0
    """Text similarity ratio (0.0 to 1.0)."""
    
    strategy: MatchStrategy = MatchStrategy.NO_MATCH
    """Strategy that produced this match."""
    
    position_delta: int = 0
    """Position difference from expected (0 = same position)."""
    
    matched_text: Optional[str] = None
    """Text of matched paragraph (for verification)."""
    
    warnings: List[str] = field(default_factory=list)
    """Warnings about match quality."""


@dataclass
class CandidateParagraph:
    """A paragraph candidate for matching."""
    
    id: str
    """Paragraph identifier."""
    
    text: str
    """Paragraph text content."""
    
    hash: str
    """Pre-computed hash."""
    
    position: int = 0
    """Position in document (0-indexed)."""


class FuzzyMatcher:
    """
    Fuzzy paragraph matching engine.
    
    Implements multiple strategies to find paragraph matches when
    exact hash comparison fails due to minor edits.
    
    Attributes:
        similarity_threshold: Minimum similarity for high-confidence match (default: 0.85)
        min_similarity: Absolute minimum similarity to consider (default: 0.50)
        position_tolerance: Maximum position difference for positional match (default: 2)
        prefix_suffix_length: Characters to check for anchor matching (default: 50)
    """
    
    def __init__(
        self,
        similarity_threshold: float = 0.85,
        min_similarity: float = 0.50,
        position_tolerance: int = 2,
        prefix_suffix_length: int = 50,
    ):
        self.similarity_threshold = similarity_threshold
        self.min_similarity = min_similarity
        self.position_tolerance = position_tolerance
        self.prefix_suffix_length = prefix_suffix_length
    
    def find_match(
        self,
        target_id: str,
        target_text: str,
        target_hash: str,
        candidates: List[CandidateParagraph],
        expected_position: Optional[int] = None,
    ) -> FuzzyMatchResult:
        """
        Find the best matching paragraph from candidates.
        
        Tries matching strategies in order of reliability:
        1. Exact hash match
        2. High similarity match
        3. Prefix/suffix anchor
        4. Positional fallback
        
        Args:
            target_id: Original paragraph ID being matched
            target_text: Original paragraph text
            target_hash: Original paragraph hash
            candidates: List of candidate paragraphs to search
            expected_position: Expected position in document (for positional match)
            
        Returns:
            FuzzyMatchResult with match details
        """
        if not candidates:
            return FuzzyMatchResult(
                matched=False,
                strategy=MatchStrategy.NO_MATCH,
                warnings=["No candidates provided"]
            )
        
        # Strategy 1: Exact hash match
        result = self._try_exact_hash(target_hash, candidates)
        if result.matched:
            return result
        
        # Strategy 2: High similarity match
        result = self._try_high_similarity(target_text, candidates)
        if result.matched and result.confidence >= self.similarity_threshold:
            return result
        
        # Strategy 3: Prefix/suffix anchor
        result = self._try_anchor_match(target_text, candidates)
        if result.matched and result.confidence >= 0.70:
            return result
        
        # Strategy 4: Positional fallback
        if expected_position is not None:
            result = self._try_positional(
                target_text, candidates, expected_position
            )
            if result.matched:
                return result
        
        # Strategy 5: Combined weak signals
        result = self._try_combined_signals(
            target_text, target_hash, candidates, expected_position
        )
        if result.matched:
            return result
        
        # No match found
        return FuzzyMatchResult(
            matched=False,
            strategy=MatchStrategy.NO_MATCH,
            warnings=[f"No match found for paragraph '{target_id}'"]
        )
    
    def _try_exact_hash(
        self,
        target_hash: str,
        candidates: List[CandidateParagraph]
    ) -> FuzzyMatchResult:
        """Strategy 1: Exact hash match."""
        for candidate in candidates:
            if candidate.hash == target_hash:
                return FuzzyMatchResult(
                    matched=True,
                    matched_id=candidate.id,
                    confidence=1.0,
                    similarity=1.0,
                    strategy=MatchStrategy.EXACT_HASH,
                    position_delta=0,
                    matched_text=candidate.text,
                )
        
        return FuzzyMatchResult(matched=False)
    
    def _try_high_similarity(
        self,
        target_text: str,
        candidates: List[CandidateParagraph]
    ) -> FuzzyMatchResult:
        """Strategy 2: High text similarity match."""
        best_match: Optional[CandidateParagraph] = None
        best_similarity = 0.0
        
        target_normalized = normalize_for_hash(target_text)
        
        for candidate in candidates:
            candidate_normalized = normalize_for_hash(candidate.text)
            similarity = calculate_similarity(target_normalized, candidate_normalized)
            
            if similarity > best_similarity:
                best_similarity = similarity
                best_match = candidate
        
        if best_match and best_similarity >= self.similarity_threshold:
            confidence = best_similarity
            warnings = []
            
            if best_similarity < 0.95:
                warnings.append(
                    f"Similarity {best_similarity:.1%} below 95% - verify match"
                )
            
            return FuzzyMatchResult(
                matched=True,
                matched_id=best_match.id,
                confidence=confidence,
                similarity=best_similarity,
                strategy=MatchStrategy.HIGH_SIMILARITY,
                matched_text=best_match.text,
                warnings=warnings,
            )
        
        # Return best candidate even if below threshold (for combined signals)
        if best_match and best_similarity >= self.min_similarity:
            return FuzzyMatchResult(
                matched=True,
                matched_id=best_match.id,
                confidence=best_similarity * 0.8,  # Reduced confidence
                similarity=best_similarity,
                strategy=MatchStrategy.HIGH_SIMILARITY,
                matched_text=best_match.text,
                warnings=[f"Similarity {best_similarity:.1%} below threshold {self.similarity_threshold:.1%}"],
            )
        
        return FuzzyMatchResult(matched=False, similarity=best_similarity)
    
    def _try_anchor_match(
        self,
        target_text: str,
        candidates: List[CandidateParagraph]
    ) -> FuzzyMatchResult:
        """Strategy 3: Prefix or suffix anchor matching."""
        if len(target_text) < self.prefix_suffix_length:
            return FuzzyMatchResult(matched=False)
        
        target_prefix = normalize_for_hash(target_text[:self.prefix_suffix_length])
        target_suffix = normalize_for_hash(target_text[-self.prefix_suffix_length:])
        
        best_match: Optional[CandidateParagraph] = None
        best_score = 0.0
        match_type: Optional[str] = None
        
        for candidate in candidates:
            if len(candidate.text) < self.prefix_suffix_length:
                continue
            
            cand_prefix = normalize_for_hash(candidate.text[:self.prefix_suffix_length])
            cand_suffix = normalize_for_hash(candidate.text[-self.prefix_suffix_length:])
            
            # Check prefix match
            prefix_sim = calculate_similarity(target_prefix, cand_prefix)
            if prefix_sim > best_score and prefix_sim >= 0.90:
                best_score = prefix_sim
                best_match = candidate
                match_type = "prefix"
            
            # Check suffix match
            suffix_sim = calculate_similarity(target_suffix, cand_suffix)
            if suffix_sim > best_score and suffix_sim >= 0.90:
                best_score = suffix_sim
                best_match = candidate
                match_type = "suffix"
        
        if best_match and best_score >= 0.90:
            # Verify with full similarity
            full_similarity = calculate_similarity(
                normalize_for_hash(target_text),
                normalize_for_hash(best_match.text)
            )
            
            strategy = (
                MatchStrategy.PREFIX_ANCHOR if match_type == "prefix"
                else MatchStrategy.SUFFIX_ANCHOR
            )
            
            return FuzzyMatchResult(
                matched=True,
                matched_id=best_match.id,
                confidence=min(best_score, full_similarity + 0.1),
                similarity=full_similarity,
                strategy=strategy,
                matched_text=best_match.text,
                warnings=[f"Matched by {match_type} anchor ({best_score:.1%} match)"],
            )
        
        return FuzzyMatchResult(matched=False)
    
    def _try_positional(
        self,
        target_text: str,
        candidates: List[CandidateParagraph],
        expected_position: int
    ) -> FuzzyMatchResult:
        """Strategy 4: Positional fallback with similarity check."""
        # Find candidates within position tolerance
        nearby_candidates = [
            c for c in candidates
            if abs(c.position - expected_position) <= self.position_tolerance
        ]
        
        if not nearby_candidates:
            return FuzzyMatchResult(matched=False)
        
        # Sort by position proximity
        nearby_candidates.sort(key=lambda c: abs(c.position - expected_position))
        
        target_normalized = normalize_for_hash(target_text)
        
        for candidate in nearby_candidates:
            candidate_normalized = normalize_for_hash(candidate.text)
            similarity = calculate_similarity(target_normalized, candidate_normalized)
            
            if similarity >= self.min_similarity:
                position_delta = candidate.position - expected_position
                
                # Confidence based on similarity and position
                position_penalty = abs(position_delta) * 0.05
                confidence = max(0.5, similarity - position_penalty)
                
                warnings = [
                    f"Positional match: position {candidate.position} "
                    f"(expected {expected_position}, delta={position_delta})"
                ]
                if similarity < self.similarity_threshold:
                    warnings.append(
                        f"Similarity {similarity:.1%} - verify this is correct paragraph"
                    )
                
                return FuzzyMatchResult(
                    matched=True,
                    matched_id=candidate.id,
                    confidence=confidence,
                    similarity=similarity,
                    strategy=MatchStrategy.POSITIONAL,
                    position_delta=position_delta,
                    matched_text=candidate.text,
                    warnings=warnings,
                )
        
        return FuzzyMatchResult(matched=False)
    
    def _try_combined_signals(
        self,
        target_text: str,
        target_hash: str,
        candidates: List[CandidateParagraph],
        expected_position: Optional[int]
    ) -> FuzzyMatchResult:
        """Strategy 5: Combine multiple weak signals."""
        scores: List[Tuple[CandidateParagraph, float, List[str]]] = []
        target_normalized = normalize_for_hash(target_text)
        
        for candidate in candidates:
            score = 0.0
            signals = []
            
            candidate_normalized = normalize_for_hash(candidate.text)
            
            # Signal 1: Text similarity (weighted 0.5)
            similarity = calculate_similarity(target_normalized, candidate_normalized)
            if similarity >= 0.30:
                score += similarity * 0.5
                signals.append(f"similarity={similarity:.1%}")
            
            # Signal 2: Length similarity (weighted 0.1)
            len_ratio = min(len(target_text), len(candidate.text)) / max(len(target_text), len(candidate.text), 1)
            if len_ratio >= 0.7:
                score += len_ratio * 0.1
                signals.append(f"length_ratio={len_ratio:.1%}")
            
            # Signal 3: Position proximity (weighted 0.2)
            if expected_position is not None:
                position_delta = abs(candidate.position - expected_position)
                if position_delta <= self.position_tolerance:
                    position_score = 1.0 - (position_delta / (self.position_tolerance + 1))
                    score += position_score * 0.2
                    signals.append(f"position_delta={position_delta}")
            
            # Signal 4: Common words (weighted 0.2)
            target_words = set(target_normalized.split())
            candidate_words = set(candidate_normalized.split())
            if target_words and candidate_words:
                common_ratio = len(target_words & candidate_words) / len(target_words | candidate_words)
                if common_ratio >= 0.3:
                    score += common_ratio * 0.2
                    signals.append(f"common_words={common_ratio:.1%}")
            
            if score >= 0.5:  # Minimum combined score
                scores.append((candidate, score, signals))
        
        if not scores:
            return FuzzyMatchResult(matched=False)
        
        # Get best combined score
        scores.sort(key=lambda x: x[1], reverse=True)
        best_candidate, best_score, best_signals = scores[0]
        
        # Must have at least 2 signals
        if len(best_signals) < 2:
            return FuzzyMatchResult(matched=False)
        
        similarity = calculate_similarity(
            target_normalized,
            normalize_for_hash(best_candidate.text)
        )
        
        return FuzzyMatchResult(
            matched=True,
            matched_id=best_candidate.id,
            confidence=min(0.75, best_score),  # Cap confidence for weak matches
            similarity=similarity,
            strategy=MatchStrategy.COMBINED_SIGNALS,
            matched_text=best_candidate.text,
            warnings=[
                f"Combined signals match (score={best_score:.2f}): {', '.join(best_signals)}",
                "Low confidence - verify this is the correct paragraph"
            ],
        )


# ============================================================================
# ENHANCED SIMILARITY ALGORITHMS
# ============================================================================

def levenshtein_distance(s1: str, s2: str) -> int:
    """
    Calculate Levenshtein (edit) distance between two strings.
    
    The Levenshtein distance is the minimum number of single-character edits
    (insertions, deletions, substitutions) required to transform s1 into s2.
    
    Uses dynamic programming with O(min(m,n)) space optimization.
    
    Args:
        s1: First string
        s2: Second string
        
    Returns:
        Integer edit distance (0 = identical)
    """
    if s1 == s2:
        return 0
    
    len1, len2 = len(s1), len(s2)
    
    if len1 == 0:
        return len2
    if len2 == 0:
        return len1
    
    # Ensure s1 is the shorter string for space optimization
    if len1 > len2:
        s1, s2 = s2, s1
        len1, len2 = len2, len1
    
    # Previous and current row of distances
    prev_row = list(range(len1 + 1))
    curr_row = [0] * (len1 + 1)
    
    for j in range(1, len2 + 1):
        curr_row[0] = j
        
        for i in range(1, len1 + 1):
            cost = 0 if s1[i - 1] == s2[j - 1] else 1
            curr_row[i] = min(
                prev_row[i] + 1,      # deletion
                curr_row[i - 1] + 1,  # insertion
                prev_row[i - 1] + cost  # substitution
            )
        
        prev_row, curr_row = curr_row, prev_row
    
    return prev_row[len1]


def levenshtein_similarity(s1: str, s2: str) -> float:
    """
    Calculate normalized Levenshtein similarity between two strings.
    
    Converts edit distance to a similarity ratio (0.0 to 1.0).
    
    Args:
        s1: First string
        s2: Second string
        
    Returns:
        Similarity ratio (1.0 = identical, 0.0 = completely different)
    """
    if not s1 and not s2:
        return 1.0
    if not s1 or not s2:
        return 0.0
    
    max_len = max(len(s1), len(s2))
    if max_len == 0:
        return 1.0
    
    distance = levenshtein_distance(s1, s2)
    return 1.0 - (distance / max_len)


def jaro_similarity(s1: str, s2: str) -> float:
    """
    Calculate Jaro similarity between two strings.
    
    Jaro similarity accounts for:
    - Number of matching characters
    - Number of transpositions (matching chars in different order)
    
    Args:
        s1: First string
        s2: Second string
        
    Returns:
        Similarity ratio (1.0 = identical, 0.0 = no matching characters)
    """
    if s1 == s2:
        return 1.0
    
    len1, len2 = len(s1), len(s2)
    
    if len1 == 0 or len2 == 0:
        return 0.0
    
    # Maximum distance for matching characters
    match_distance = max(len1, len2) // 2 - 1
    if match_distance < 0:
        match_distance = 0
    
    s1_matches = [False] * len1
    s2_matches = [False] * len2
    
    matches = 0
    transpositions = 0
    
    # Find matching characters
    for i in range(len1):
        start = max(0, i - match_distance)
        end = min(i + match_distance + 1, len2)
        
        for j in range(start, end):
            if s2_matches[j] or s1[i] != s2[j]:
                continue
            s1_matches[i] = True
            s2_matches[j] = True
            matches += 1
            break
    
    if matches == 0:
        return 0.0
    
    # Count transpositions
    k = 0
    for i in range(len1):
        if not s1_matches[i]:
            continue
        while not s2_matches[k]:
            k += 1
        if s1[i] != s2[k]:
            transpositions += 1
        k += 1
    
    transpositions //= 2
    
    return (
        (matches / len1) +
        (matches / len2) +
        ((matches - transpositions) / matches)
    ) / 3.0


def jaro_winkler_similarity(s1: str, s2: str, prefix_weight: float = 0.1) -> float:
    """
    Calculate Jaro-Winkler similarity between two strings.
    
    Jaro-Winkler extends Jaro similarity by giving extra weight to
    strings that share a common prefix (up to 4 characters).
    
    This makes it particularly good for:
    - Names and short strings
    - Detecting typos at the beginning of words
    - Matching strings where prefixes are important
    
    Args:
        s1: First string
        s2: Second string
        prefix_weight: Weight for common prefix boost (default: 0.1, max: 0.25)
        
    Returns:
        Similarity ratio (1.0 = identical, 0.0 = very different)
    """
    # Ensure prefix_weight doesn't exceed 0.25 (standard limit)
    prefix_weight = min(prefix_weight, 0.25)
    
    jaro_sim = jaro_similarity(s1, s2)
    
    # Find common prefix length (max 4 characters)
    prefix_len = 0
    max_prefix = min(len(s1), len(s2), 4)
    
    for i in range(max_prefix):
        if s1[i] == s2[i]:
            prefix_len += 1
        else:
            break
    
    # Apply Winkler modification
    return jaro_sim + (prefix_len * prefix_weight * (1 - jaro_sim))


def calculate_similarity_enhanced(
    text1: str, 
    text2: str,
    weights: Optional[Dict[str, float]] = None
) -> float:
    """
    Calculate enhanced similarity using multiple algorithms.
    
    Combines three similarity measures with weighted average:
    - difflib SequenceMatcher: Good for general text comparison
    - Levenshtein: Good for typos and character-level edits
    - Jaro-Winkler: Good for prefix-heavy matching
    
    Args:
        text1: First text string
        text2: Second text string
        weights: Optional custom weights dict with keys:
                 'difflib', 'levenshtein', 'jaro_winkler'
                 
    Returns:
        Combined similarity ratio (0.0 to 1.0)
    """
    if not text1 and not text2:
        return 1.0
    if not text1 or not text2:
        return 0.0
    
    # Default weights optimized for paragraph matching
    if weights is None:
        weights = {
            'difflib': 0.40,       # Best for sequence matching
            'levenshtein': 0.35,   # Best for edit distance
            'jaro_winkler': 0.25,  # Best for prefix similarity
        }
    
    # Calculate individual similarities
    difflib_sim = difflib.SequenceMatcher(None, text1, text2, autojunk=False).ratio()
    levenshtein_sim = levenshtein_similarity(text1, text2)
    jaro_winkler_sim = jaro_winkler_similarity(text1, text2)
    
    # Weighted average
    combined = (
        weights.get('difflib', 0.4) * difflib_sim +
        weights.get('levenshtein', 0.35) * levenshtein_sim +
        weights.get('jaro_winkler', 0.25) * jaro_winkler_sim
    )
    
    return combined


def calculate_similarity(text1: str, text2: str) -> float:
    """
    Calculate similarity ratio between two texts.
    
    ENHANCED VERSION: Uses hybrid algorithm combining:
    - difflib.SequenceMatcher (40% weight) - sequence matching
    - Levenshtein distance (35% weight) - character edits
    - Jaro-Winkler (25% weight) - prefix-weighted similarity
    
    Both texts should be pre-normalized for best results.
    
    Args:
        text1: First text string
        text2: Second text string
        
    Returns:
        Similarity ratio from 0.0 (completely different) to 1.0 (identical)
    """
    return calculate_similarity_enhanced(text1, text2)


def find_best_match(
    target_text: str,
    target_hash: str,
    candidates: Dict[str, str],
    target_id: Optional[str] = None,
    expected_position: Optional[int] = None,
    threshold: float = 0.85,
) -> FuzzyMatchResult:
    """
    Convenience function to find best matching paragraph.
    
    Args:
        target_text: Text of paragraph to match
        target_hash: Hash of paragraph to match
        candidates: Dictionary mapping paragraph IDs to text
        target_id: Original paragraph ID (for logging)
        expected_position: Expected position in document
        threshold: Minimum similarity threshold
        
    Returns:
        FuzzyMatchResult with match details
    """
    # Build candidate list
    candidate_list = []
    sorted_ids = sorted(candidates.keys(), key=_paragraph_sort_key)
    
    for i, para_id in enumerate(sorted_ids):
        text = candidates[para_id]
        candidate_list.append(CandidateParagraph(
            id=para_id,
            text=text,
            hash=compute_paragraph_hash(text),
            position=i,
        ))
    
    # Create matcher and find match
    matcher = FuzzyMatcher(similarity_threshold=threshold)
    return matcher.find_match(
        target_id=target_id or "unknown",
        target_text=target_text,
        target_hash=target_hash,
        candidates=candidate_list,
        expected_position=expected_position,
    )


def batch_match_paragraphs(
    base_paragraphs: List[Dict[str, Any]],
    current_paragraphs: Dict[str, str],
    threshold: float = 0.85,
) -> Dict[str, FuzzyMatchResult]:
    """
    Match multiple paragraphs from base state to current state.
    
    Efficiently matches all paragraphs, avoiding duplicate matches.
    
    Args:
        base_paragraphs: List of paragraph fingerprints from base state
                        [{"id": "para-0", "hash": "...", "text": "..."}]
        current_paragraphs: Current paragraph map {id: text}
        threshold: Minimum similarity threshold
        
    Returns:
        Dictionary mapping base paragraph IDs to their match results
    """
    results: Dict[str, FuzzyMatchResult] = {}
    matched_current_ids: set = set()
    
    # Build candidate list from current paragraphs
    sorted_current_ids = sorted(current_paragraphs.keys(), key=_paragraph_sort_key)
    all_candidates = [
        CandidateParagraph(
            id=para_id,
            text=current_paragraphs[para_id],
            hash=compute_paragraph_hash(current_paragraphs[para_id]),
            position=i,
        )
        for i, para_id in enumerate(sorted_current_ids)
    ]
    
    matcher = FuzzyMatcher(similarity_threshold=threshold)
    
    # Sort base paragraphs by position for consistent ordering
    sorted_base = sorted(
        base_paragraphs,
        key=lambda p: _paragraph_sort_key(p.get("id", ""))
    )
    
    for i, base_para in enumerate(sorted_base):
        para_id = base_para.get("id", f"para-{i}")
        para_hash = base_para.get("hash", "")
        para_text = base_para.get("text", "")
        
        # Filter out already matched candidates
        available_candidates = [
            c for c in all_candidates if c.id not in matched_current_ids
        ]
        
        if not available_candidates:
            results[para_id] = FuzzyMatchResult(
                matched=False,
                strategy=MatchStrategy.NO_MATCH,
                warnings=["No available candidates remaining"]
            )
            continue
        
        result = matcher.find_match(
            target_id=para_id,
            target_text=para_text,
            target_hash=para_hash,
            candidates=available_candidates,
            expected_position=i,
        )
        
        results[para_id] = result
        
        # Mark matched candidate as used
        if result.matched and result.matched_id:
            matched_current_ids.add(result.matched_id)
    
    return results


def get_conflict_type_from_match(
    match_result: FuzzyMatchResult,
    original_id: str,
) -> str:
    """
    Determine conflict type from match result.
    
    Args:
        match_result: Result from fuzzy matching
        original_id: Original paragraph ID
        
    Returns:
        ConflictType string value
    """
    from shared.models.fingerprint import ConflictType
    
    if not match_result.matched:
        return ConflictType.PARAGRAPH_DELETED.value
    
    if match_result.strategy == MatchStrategy.EXACT_HASH:
        return ConflictType.NONE.value
    
    if match_result.matched_id != original_id:
        return ConflictType.PARAGRAPH_MOVED.value
    
    if match_result.similarity >= 0.85:
        return ConflictType.MINOR_EDIT.value
    elif match_result.similarity >= 0.50:
        return ConflictType.MAJOR_EDIT.value
    else:
        return ConflictType.CONTENT_REPLACED.value
