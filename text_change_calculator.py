"""
Text Change Calculator Service
Calculates text differences between original and processed text

This service handles:
- Text normalization and cleaning
- Tag stripping from AI-processed text
- Diff calculation using diff-match-patch algorithm
- Diff splitting and chunking for Word API compliance (254-char limit)
- Run boundary calculation

The actual application of changes to Word documents happens in the frontend
using Word.js APIs, as those require Office Add-in context.
"""

import logging
import re
from typing import List, Tuple, Dict, Optional

logger = logging.getLogger(__name__)

# Try to import diff-match-patch, fallback to basic diff if not available
try:
    from diff_match_patch import diff_match_patch
    DIFF_AVAILABLE = True
except ImportError:
    try:
        # Alternative import path
        from diffmatchpatch import diff_match_patch
        DIFF_AVAILABLE = True
    except ImportError:
        logger.warning("diff-match-patch not available, using basic diff")
        DIFF_AVAILABLE = False


class TextChangeCalculator:
    """Service for calculating text changes between original and processed text"""
    
    # Diff operation types
    DIFF_EQUAL = 0
    DIFF_DELETE = -1
    DIFF_INSERT = 1
    
    # Chunk size threshold for pre-diffing chunking (10,000 chars)
    # Texts larger than this will be split into chunks before diffing
    CHUNK_SIZE_THRESHOLD = 10000
    
    def __init__(self):
        if DIFF_AVAILABLE:
            self.dmp = diff_match_patch()
        else:
            self.dmp = None
    
    def normalize_text(self, text: str) -> str:
        """
        Normalize text for diff comparison
        
        Args:
            text: Text to normalize
            
        Returns:
            Normalized text
        """
        if not text:
            return ""
        
        # Convert non-breaking spaces to regular spaces
        normalized = text.replace('\u00A0', ' ')
        
        # Normalize all line breaks to \n
        normalized = re.sub(r'\r\n|\r', '\n', normalized)
        
        # Trim whitespace
        normalized = normalized.strip()
        
        return normalized
    
    def strip_tags(self, tagged_text: str) -> str:
        """
        Strip semantic tags from AI-processed text
        
        Args:
            tagged_text: Text with <para>, <list_lvl_N>, etc. tags
            
        Returns:
            Clean text without tags
        """
        if not tagged_text:
            return ""
        
        # Remove all tag patterns
        # List tags: <list_lvl_N ...>content</list_lvl_N>
        tagged_text = re.sub(r'<list_lvl_\d+[^>]*>', '', tagged_text)
        tagged_text = re.sub(r'</list_lvl_\d+>', '', tagged_text)
        
        # Paragraph tags: <para>content</para>
        tagged_text = re.sub(r'<para>', '', tagged_text)
        tagged_text = re.sub(r'</para>', '', tagged_text)
        
        # Comment tags: <comment>content</comment>
        tagged_text = re.sub(r'<comment>', '', tagged_text)
        tagged_text = re.sub(r'</comment>', '', tagged_text)
        
        # Footnote tags: <footnote>content</footnote>
        tagged_text = re.sub(r'<footnote>', '', tagged_text)
        tagged_text = re.sub(r'</footnote>', '', tagged_text)
        
        # Trim whitespace
        return tagged_text.strip()
    
    def calculate_diffs(
        self,
        original_text: str,
        processed_text: str,
        run_boundaries: Optional[List[int]] = None
    ) -> Dict:
        """
        Calculate text differences between original and processed text
        
        Args:
            original_text: Original text from Word document
            processed_text: AI-processed text (may contain tags)
            run_boundaries: Optional list of run boundary positions for splitting
            
        Returns:
            Dictionary with:
            - operations: List of [diff_type, text] operations
            - stats: Statistics about the diff calculation
        """
        if not DIFF_AVAILABLE:
            raise ValueError("diff-match-patch library not available")
        
        # Log Lexie output with tags (before cleaning)
        logger.info(f"[Editor AI Output] Lexie output with tags - Length: {len(processed_text)} chars | Preview: {processed_text[:200]}{'...' if len(processed_text) > 200 else ''}")
        
        # Step 1: Strip tags from processed text
        clean_processed = self.strip_tags(processed_text)
        clean_processed = clean_processed.replace('\n', ' ')
        
        # Log Lexie output cleaned (after tag stripping)
        logger.info(f"[Editor AI Output] Lexie output cleaned - Length: {len(clean_processed)} chars | Preview: {clean_processed[:200]}{'...' if len(clean_processed) > 200 else ''}")
        
        # Step 2: Filter placeholder text from original
        original_clean = original_text.replace("Click or tap here to enter text", "")
        
        # Step 3: Normalize both texts
        normalized_original = self.normalize_text(original_clean)
        normalized_processed = self.normalize_text(clean_processed)
        
        # Step 4: Calculate diffs using diff-match-patch
        # Use chunking for large texts to improve performance and avoid timeouts
        max_length = max(len(normalized_original), len(normalized_processed))
        
        if max_length > self.CHUNK_SIZE_THRESHOLD:
            logger.info(f"Text size ({max_length} chars) exceeds threshold ({self.CHUNK_SIZE_THRESHOLD}), using chunked diffing")
            diffs = self._calculate_diffs_chunked(normalized_original, normalized_processed)
        else:
            timeout = self._calculate_diff_timeout(normalized_original, normalized_processed)
            logger.debug(f"diff timeout set to {timeout:.2f}s based on text size")
            self.dmp.Diff_Timeout = timeout
            diffs = self.dmp.diff_main(normalized_original, normalized_processed)
            
            self.dmp.diff_cleanupSemantic(diffs)
        
        logger.info(f"[Editor AI Output] Calculated {len(diffs)} diff operations")
        
        # Step 5: Split diffs at run boundaries if provided
        if run_boundaries:
            split_diffs = self._split_diffs_at_boundaries(diffs, run_boundaries)
        else:
            split_diffs = diffs
        
        # Step 6: Chunk operations to 254-char limit (Word API requirement)
        chunked_diffs = self._chunk_diffs_for_word_api(split_diffs)
        
        # Step 7: Validate all operations are under 254 chars
        invalid_ops = [
            (op_type, text) for op_type, text in chunked_diffs
            if text and len(text) > 254
        ]
        
        if invalid_ops:
            logger.error(f"Found {len(invalid_ops)} operations exceeding 254 chars")
            raise ValueError(
                f"Text chunking failed - {len(invalid_ops)} operations exceed 254 characters"
            )
        
        # Convert to list format for JSON serialization
        operations = [
            {"type": op_type, "text": text}
            for op_type, text in chunked_diffs
        ]
        
        stats = {
            "total_operations": len(operations),
            "original_length": len(original_text),
            "processed_length": len(processed_text),
            "clean_processed_length": len(clean_processed),
            "max_operation_length": max((len(op["text"]) for op in operations), default=0)
        }
        
        return {
            "operations": operations,
            "stats": stats,
            "clean_processed_text": clean_processed
        }
    
    def _split_diffs_at_boundaries(
        self,
        diffs: List[Tuple[int, str]],
        run_boundaries: List[int]
    ) -> List[Tuple[int, str]]:
        """
        Split diffs at run boundaries
        
        Args:
            diffs: List of (diff_type, text) tuples
            run_boundaries: List of boundary positions
            
        Returns:
            List of split diff operations
        """
        split_diffs = []
        original_position = 0
        
        for diff_type, text in diffs:
            if diff_type == self.DIFF_EQUAL or diff_type == self.DIFF_DELETE:
                # Split at boundaries for EQUAL and DELETE
                segments = self._split_text_at_boundaries(
                    text, original_position, run_boundaries
                )
                for segment in segments:
                    split_diffs.append((diff_type, segment))
                original_position += len(text)
            else:  # DIFF_INSERT
                # Don't split INSERTS by original boundaries
                split_diffs.append((diff_type, text))
        
        return split_diffs
    
    def _split_text_at_boundaries(
        self,
        text: str,
        start_position: int,
        boundaries: List[int]
    ) -> List[str]:
        """
        Split text at boundary positions
        
        Args:
            text: Text to split
            start_position: Starting position in original text
            boundaries: List of boundary positions
            
        Returns:
            List of text segments
        """
        segments = []
        text_offset = 0
        current_pos = start_position
        
        while text_offset < len(text):
            # Find which boundary range we're in
            boundary_index = self._find_boundary_index(current_pos, boundaries)
            if boundary_index == -1:
                # No more boundaries, add remaining text
                if text_offset < len(text):
                    segments.append(text[text_offset:])
                break
            
            # Calculate segment up to next boundary
            boundary_end = boundaries[boundary_index + 1] if boundary_index + 1 < len(boundaries) else current_pos + len(text)
            available_in_boundary = boundary_end - current_pos
            remaining_text = len(text) - text_offset
            take_length = min(available_in_boundary, remaining_text)
            
            if take_length > 0:
                segments.append(text[text_offset:text_offset + take_length])
                current_pos += take_length
                text_offset += take_length
            else:
                break
        
        return segments if segments else [text]
    
    def _find_boundary_index(self, position: int, boundaries: List[int]) -> int:
        """Find which boundary range contains the position"""
        for i in range(len(boundaries) - 1):
            if boundaries[i] <= position < boundaries[i + 1]:
                return i
        return -1
    
    def _chunk_diffs_for_word_api(
        self,
        diffs: List[Tuple[int, str]]
    ) -> List[Tuple[int, str]]:
        """
        Chunk diff operations to ensure all are under 254 characters
        (Word API search limit)
        
        Args:
            diffs: List of (diff_type, text) tuples
            
        Returns:
            List of chunked diff operations
        """
        chunked_diffs = []
        max_length = 254
        
        for diff_type, text in diffs:
            if len(text) < max_length:
                chunked_diffs.append((diff_type, text))
            else:
                # Chunk the text
                chunks = self._chunk_text(text, max_length)
                for chunk in chunks:
                    chunked_diffs.append((diff_type, chunk))
        
        return chunked_diffs
    
    def _chunk_text(self, text: str, max_length: int) -> List[str]:
        """
        Chunk text into pieces strictly under max_length
        
        Args:
            text: Text to chunk
            max_length: Maximum length per chunk (must be strictly less than this)
            
        Returns:
            List of text chunks
        """
        if len(text) < max_length:
            return [text]
        
        chunks = []
        current_pos = 0
        
        while current_pos < len(text):
            # Calculate safe chunk end - ensure we're always under max_length
            # Use max_length - 1 to leave room for edge cases
            safe_chunk_end = min(current_pos + max_length - 1, len(text))
            
            # Try to break at word boundary if not at end
            if safe_chunk_end < len(text):
                break_point = -1
                min_break_point = current_pos + int(max_length * 0.6)
                
                # Look backwards for a space or punctuation
                # Start from safe_chunk_end - 1 to ensure we never exceed max_length
                for i in range(safe_chunk_end - 1, min_break_point - 1, -1):
                    char = text[i]
                    if char in (' ', '.', ',', ';', '\n'):
                        # Break after the delimiter (i + 1), but ensure we don't exceed max_length
                        candidate_break = i + 1
                        # Ensure candidate_break doesn't exceed safe limit
                        if candidate_break - current_pos < max_length:
                            break_point = candidate_break
                        else:
                            # If including delimiter would exceed, break before it
                            break_point = i
                        break
                
                if break_point > current_pos and break_point - current_pos < max_length:
                    chunk_end = break_point
                else:
                    # No good break point found, use safe chunk end
                    chunk_end = safe_chunk_end
            else:
                # At end of text, use safe chunk end
                chunk_end = safe_chunk_end
            
            chunk = text[current_pos:chunk_end]
            
            # Final safety check - ensure chunk is strictly under max_length
            if len(chunk) >= max_length:
                # Force truncate to max_length - 1 if somehow we exceeded
                chunk = text[current_pos:current_pos + max_length - 1]
                chunk_end = current_pos + max_length - 1
            
            if chunk.strip():  # Only add non-empty chunks
                chunks.append(chunk)
            
            # Validate chunk length (should never trigger now, but keep as safety)
            if len(chunk) >= max_length:
                raise ValueError(
                    f"Chunking failed: generated {len(chunk)} char chunk exceeding {max_length} limit"
                )
            
            current_pos = chunk_end
        
        return chunks
    
    def calculate_run_boundaries(self, text_runs: List[Dict]) -> List[int]:
        """
        Calculate run boundary positions from text runs
        
        Args:
            text_runs: List of text run objects with 'text' field
            
        Returns:
            List of boundary positions
        """
        boundaries = [0]
        current_position = 0
        
        for run in text_runs:
            run_text = run.get('text', '')
            # Filter placeholder text
            if 'Click or tap here to enter text' not in run_text:
                current_position += len(run_text)
                boundaries.append(current_position)
        
        return boundaries

    def _calculate_diff_timeout(self, text_a: str, text_b: str) -> float:
        """
        Scale the diff timeout with the amount of text being diffed.

        This keeps the default ~1 second for short edits but gives longer
        passages progressively more time while capping the ceiling to avoid
        runaway computations. We align with the heuristic used by popular
        dynamic timeout designs, where the timeout grows linearly with input
        size (scaled per character) but is bounded.
        """
        max_timeout = 600.0  # 10 minutes maximum
        base_timeout = 1.0
        per_char_timeout = 0.00025
        total_length = max(len(text_a), len(text_b))
        scaled_timeout = base_timeout + per_char_timeout * total_length
        return min(max(scaled_timeout, base_timeout), max_timeout)
    
    def _split_text_at_natural_boundaries(self, text: str, chunk_size: int) -> List[Tuple[int, str]]:
        """
        Split text into chunks at natural boundaries (sentences, paragraphs).
        
        Args:
            text: Text to split
            chunk_size: Target chunk size
            
        Returns:
            List of (offset, chunk) tuples where offset is the position in original text
        """
        if len(text) <= chunk_size:
            return [(0, text)]
        
        chunks = []
        current_pos = 0
        
        while current_pos < len(text):
            # Calculate target end position
            target_end = min(current_pos + chunk_size, len(text))
            
            # If we're at the end, add remaining text
            if target_end >= len(text):
                if current_pos < len(text):
                    chunks.append((current_pos, text[current_pos:]))
                break
            
            # Try to find a natural break point near the target end
            # Look for sentence endings (. ! ?) or paragraph breaks (\n\n)
            break_point = -1
            search_start = max(target_end - chunk_size // 3, current_pos + chunk_size // 2)
            
            # First, try to find paragraph breaks
            para_break = text.find('\n\n', search_start, target_end + 100)
            if para_break != -1:
                break_point = para_break + 2
            else:
                # Look for sentence endings
                for i in range(target_end, search_start - 1, -1):
                    if i < len(text) and text[i] in ('.', '!', '?'):
                        # Check if it's followed by space or newline
                        if i + 1 < len(text) and text[i + 1] in (' ', '\n', '\t'):
                            break_point = i + 1
                            break
                
                # If no sentence break found, try word boundaries (spaces)
                if break_point == -1:
                    for i in range(target_end, search_start - 1, -1):
                        if i < len(text) and text[i] == ' ':
                            break_point = i + 1
                            break
            
            # If we found a break point, use it; otherwise use target_end
            if break_point > current_pos:
                chunk_end = break_point
            else:
                chunk_end = target_end
            
            chunk = text[current_pos:chunk_end]
            if chunk.strip():  # Only add non-empty chunks
                chunks.append((current_pos, chunk))
            
            current_pos = chunk_end
        
        return chunks if chunks else [(0, text)]
    
    def _calculate_diffs_chunked(
        self,
        text1: str,
        text2: str
    ) -> List[Tuple[int, str]]:
        """
        Calculate diffs for large texts by splitting into chunks first.
        
        This method splits both texts into chunks at natural boundaries,
        then diffs corresponding chunks. This prevents timeout issues with
        very large texts while maintaining accuracy.
        
        Args:
            text1: First text to diff
            text2: Second text to diff
            
        Returns:
            List of diff tuples
        """
        # Split both texts into chunks
        chunks1 = self._split_text_at_natural_boundaries(text1, self.CHUNK_SIZE_THRESHOLD)
        chunks2 = self._split_text_at_natural_boundaries(text2, self.CHUNK_SIZE_THRESHOLD)
        
        # Calculate timeout for individual chunks
        chunk_timeout = self._calculate_diff_timeout(
            chunks1[0][1] if chunks1 else "",
            chunks2[0][1] if chunks2 else ""
        )
        self.dmp.Diff_Timeout = chunk_timeout
        
        all_diffs = []
        
        # Use a simple alignment: diff chunks in order
        # This is a simplified approach - for more accuracy, we could use
        # a more sophisticated alignment algorithm
        max_chunks = max(len(chunks1), len(chunks2))
        
        for i in range(max_chunks):
            chunk1_text = chunks1[i][1] if i < len(chunks1) else ""
            chunk2_text = chunks2[i][1] if i < len(chunks2) else ""
            
            # Diff this chunk pair
            chunk_diffs = self.dmp.diff_main(chunk1_text, chunk2_text)
            self.dmp.diff_cleanupSemantic(chunk_diffs)
            
            all_diffs.extend(chunk_diffs)
        
        # Clean up merged diffs
        self.dmp.diff_cleanupMerge(all_diffs)
        
        logger.info(f"Chunked diffing: {len(chunks1)} chunks in text1, {len(chunks2)} chunks in text2, {len(all_diffs)} total diff operations")
        
        return all_diffs


# Create singleton instance
_calculator = None

def get_calculator() -> TextChangeCalculator:
    """Get singleton instance of TextChangeCalculator"""
    global _calculator
    if _calculator is None:
        _calculator = TextChangeCalculator()
    return _calculator

