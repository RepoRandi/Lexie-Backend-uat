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
from typing import List, Tuple, Dict, Optional, Any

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
    
    def __init__(self):
        if DIFF_AVAILABLE:
            self.dmp = diff_match_patch()
        else:
            self.dmp = None
    
    def normalize_text(self, text: str) -> str:
        """
        Normalize text for diff comparison
        
        This function normalizes whitespace consistently so that diff-match-patch
        can find common substrings. Key changes:
        - Normalizes all whitespace (spaces, tabs, newlines) to single spaces
        - Preserves word boundaries to maintain matching opportunities
        - Trims leading/trailing whitespace
        
        Args:
            text: Text to normalize
            
        Returns:
            Normalized text with consistent whitespace
        """
        if not text:
            return ""
        
        # Convert non-breaking spaces to regular spaces
        normalized = text.replace('\u00A0', ' ')
        
        # Normalize all line breaks to spaces (consistent with processed text)
        # This ensures both original and processed have same whitespace treatment
        normalized = re.sub(r'\r\n|\r|\n', ' ', normalized)
        
        # Normalize multiple spaces/tabs to single space
        # This prevents whitespace differences from breaking matching
        normalized = re.sub(r'[ \t]+', ' ', normalized)
        
        # Trim whitespace
        normalized = normalized.strip()
        
        return normalized
    
    def extract_paragraph_breaks(self, tagged_text: str) -> List[int]:
        """
        Extract paragraph break positions from tagged text BEFORE stripping tags.
        Returns positions in the original tagged text where paragraphs end.
        
        Detects both <para> tags and <list_lvl_X> tags as paragraph boundaries,
        since list items also represent structural breaks.
        
        Args:
            tagged_text: Text with <para> and/or <list_lvl_X> tags
            
        Returns:
            List of character positions where paragraphs end (after closing tags)
        """
        if not tagged_text:
            return []
        
        para_breaks = []
        
        # Find all </para> closing tags and record positions after them
        for match in re.finditer(r'</para>', tagged_text):
            para_breaks.append(match.end())
        
        # CRITICAL FIX: Also detect </list_lvl_X> closing tags as paragraph boundaries
        # List items (like numbered clauses 3.1, 3.2) also represent structural breaks
        for match in re.finditer(r'</list_lvl_\d+>', tagged_text):
            para_breaks.append(match.end())

        return sorted(para_breaks)  # Sort to ensure order
    
    def map_paragraph_breaks_to_normalized(
        self, 
        tagged_text: str, 
        clean_text: str, 
        normalized_text: str,
        para_breaks: List[int]
    ) -> List[int]:
        """
        Map paragraph break positions from tagged text to normalized text positions.
        
        Strategy: Track character positions through tag removal and normalization.
        
        Args:
            tagged_text: Original text with tags
            clean_text: Text after stripping tags
            normalized_text: Text after normalization
            para_breaks: Paragraph break positions in tagged_text
            
        Returns:
            List of paragraph break positions in normalized_text
        """
        if not para_breaks:
            return []

        # Improved approach: Map through clean_text first, then normalize
        # Step 1: Map para_breaks from tagged_text to clean_text positions
        clean_breaks = []
        tagged_pos = 0
        clean_pos = 0
        
        for break_pos in para_breaks:
            # Advance through tagged_text until we reach the break position
            while tagged_pos < break_pos and tagged_pos < len(tagged_text):
                char = tagged_text[tagged_pos]
                
                # Check if we're entering or exiting a tag
                if char == '<':
                    # Skip entire tag (don't advance clean_pos)
                    tag_end = tagged_text.find('>', tagged_pos)
                    if tag_end != -1:
                        tagged_pos = tag_end + 1
                        continue
                
                # Regular character - advance both positions
                tagged_pos += 1
                clean_pos += 1
            
            # When we reach the break position, record the clean position
            if tagged_pos == break_pos:
                clean_breaks.append(clean_pos)
        
        # Step 2: Map clean_breaks to normalized_text positions
        # Since normalization can collapse whitespace, we need to find positions in normalized_text
        # by matching text content around the break points
        normalized_breaks = []
        mapping_failures = 0
        end_breaks_added = 0
        
        for clean_break in clean_breaks:
            # If a break lands at/after end of clean_text, it's often due to tag stripping + .strip()
            # removing trailing whitespace/newlines. Treat "near-end" as a valid end-of-text break.
            if clean_break >= len(clean_text):
                if clean_break >= max(0, len(clean_text) - 3):
                    normalized_breaks.append(len(normalized_text))
                    end_breaks_added += 1
                continue
            
            # Get text segment around the break (before and after)
            # Use a reasonable window to find the position in normalized text
            window_size = 50
            start = max(0, clean_break - window_size)
            end = min(len(clean_text), clean_break + window_size)
            segment = clean_text[start:end]
            
            # Normalize the segment
            normalized_segment = self.normalize_text(segment)
            
            # Find this segment in normalized_text
            if normalized_segment:
                # Find the segment in normalized_text
                idx = normalized_text.find(normalized_segment)
                if idx != -1:
                    # Calculate the break position within the segment
                    offset_in_segment = clean_break - start
                    # Approximate the normalized position (normalization may change length)
                    # Use proportional mapping
                    if len(segment) > 0:
                        normalized_offset = int((offset_in_segment / len(segment)) * len(normalized_segment))
                        normalized_breaks.append(idx + normalized_offset)
                else:
                    # Fallback: try to find a shorter prefix
                    prefix_len = min(20, len(normalized_segment))
                    idx = normalized_text.find(normalized_segment[:prefix_len])
                    if idx != -1:
                        normalized_breaks.append(idx)
                    else:
                        mapping_failures += 1

        return sorted(set(normalized_breaks))
    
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
        
        # Step 1: Extract paragraph break positions BEFORE stripping tags
        para_breaks_tagged = self.extract_paragraph_breaks(processed_text)
        logger.debug(f"Extracted {len(para_breaks_tagged)} paragraph breaks from tagged text")

        # NEW: Derive structural type (para vs list) for each paragraph break in tagged text
        # This lets us later tell the editor whether a split INSERT should become a <para>
        # (plain paragraph) or stay as a list item (<list_lvl_X>).
        para_structures_tagged: List[Dict[str, Any]] = []
        if processed_text and para_breaks_tagged:
            try:
                import re as _re
                # Find all closing tags for paragraphs and list items, with their end positions
                tag_pattern = _re.compile(r'</para>|</list_lvl_(\d+)>')
                for match in tag_pattern.finditer(processed_text):
                    end_pos = match.end()
                    if end_pos not in para_breaks_tagged:
                        # Only keep tags that we also recorded as breaks
                        continue
                    full_tag = match.group(0)
                    if full_tag == '</para>':
                        structure = "para"
                        list_level = None
                    else:
                        structure = "list"
                        # Capture level from the closing tag, if available
                        try:
                            level_str = match.group(1)
                            list_level = int(level_str) if level_str is not None else None
                        except Exception:
                            list_level = None
                    para_structures_tagged.append(
                        {
                            "tagged_pos": end_pos,
                            "structure": structure,
                            "list_level": list_level,
                        }
                    )
            except Exception:
                # If anything goes wrong, fall back gracefully with empty metadata
                para_structures_tagged = []
        
        # Step 2: Strip tags from processed text
        clean_processed = self.strip_tags(processed_text)
        # Don't replace newlines here - let normalization handle it consistently
        
        # Log Lexie output cleaned (after tag stripping)
        logger.info(f"[Editor AI Output] Lexie output cleaned - Length: {len(clean_processed)} chars | Preview: {clean_processed[:200]}{'...' if len(clean_processed) > 200 else ''}")
        
        # Step 2: Filter placeholder text from original
        original_clean = original_text.replace("Click or tap here to enter text", "")
        
        # Step 3: Normalize both texts with consistent whitespace handling
        normalized_original = self.normalize_text(original_clean)
        normalized_processed = self.normalize_text(clean_processed)
        
        # Step 3.5: Map paragraph breaks to normalized text positions
        para_breaks_normalized = self.map_paragraph_breaks_to_normalized(
            processed_text,
            clean_processed,
            normalized_processed,
            para_breaks_tagged,
        )
        logger.debug(f"Mapped {len(para_breaks_normalized)} paragraph breaks to normalized positions")

        # Map structural metadata (para vs list) to normalized positions using the same mapping
        para_structures_normalized: List[Dict[str, Any]] = []
        if para_structures_tagged:
            tagged_positions = [m["tagged_pos"] for m in para_structures_tagged]
            normalized_positions = self.map_paragraph_breaks_to_normalized(
                processed_text,
                clean_processed,
                normalized_processed,
                tagged_positions,
            )
            for meta, norm_pos in zip(para_structures_tagged, normalized_positions):
                para_structures_normalized.append(
                    {
                        "normalized_pos": norm_pos,
                        "structure": meta.get("structure"),
                        "list_level": meta.get("list_level"),
                    }
                )

        # Step 4: Calculate diffs using diff-match-patch
        # Set timeout to allow diff-match-patch to find matches even in large texts
        # Without timeout, it may give up early and produce single delete+insert
        max_length = max(len(normalized_original), len(normalized_processed))
        if max_length > 0:
            # Calculate timeout: base 1s + 0.00025s per character, max 600s (10 min)
            timeout = min(1.0 + (max_length * 0.00025), 600.0)
            self.dmp.Diff_Timeout = timeout
        else:
            self.dmp.Diff_Timeout = 1.0

        # Use diff_main with timeout - this gives the algorithm time to find common substrings
        diffs = self.dmp.diff_main(normalized_original, normalized_processed)

        self.dmp.diff_cleanupSemantic(diffs)

        ops_after_cleanup = len(diffs)
        equal_after = sum(1 for d in diffs if d[0] == self.DIFF_EQUAL)
        total_chars_equal = sum(len(d[1]) for d in diffs if d[0] == self.DIFF_EQUAL)
        similarity_ratio = (
            total_chars_equal / max(len(normalized_original), len(normalized_processed))
            if max(len(normalized_original), len(normalized_processed)) > 0
            else 0
        )

        # If similarity is very low (no equal ops or < 10% similarity), try word-based diff
        # This can find matches even when character-level diff fails
        if equal_after == 0 or similarity_ratio < 0.1:
            word_diffs = self._calculate_word_based_diffs(normalized_original, normalized_processed)
            if word_diffs and sum(1 for d in word_diffs if d[0] == self.DIFF_EQUAL) > 0:
                # Word-based diff found matches, use it instead
                diffs = word_diffs
        
        logger.info(f"[Editor AI Output] Calculated {len(diffs)} diff operations")

        # Step 4.5: Refine large replace pairs into granular edits.
        # Motivation (runtime evidence): diff_cleanupSemantic can collapse a paragraph-level change into
        # a big DELETE+INSERT, which prevents "microedits on original text first".
        # We re-diff each large (DELETE -> INSERT) pair locally to recover smaller operations.
        diffs = self._refine_replace_pairs(diffs)
        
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
        
        # Step 8: Annotate operations with paragraph metadata
        # Track position in normalized processed text to determine which INSERTs should create paragraphs
        # and whether they should become plain paragraphs (<para>) or list items (<list_lvl_X>).
        operations = self._annotate_operations_with_paragraphs(
            chunked_diffs,
            para_breaks_normalized,
            normalized_processed,
            para_structures_normalized,
        )

        # Provide the frontend with the AI-intended structural sequence derived from tags.
        # This is used to decide merges/splits based on backend intent, not heuristics.
        expected_structures = [
            {"structure": s.get("structure"), "list_level": s.get("list_level")}
            for s in (para_structures_normalized or [])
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
            "clean_processed_text": clean_processed,
            "expected_structures": expected_structures,
        }

    def _refine_replace_pairs(self, diffs: List[Tuple[int, str]]) -> List[Tuple[int, str]]:
        """
        Refine large (DELETE -> INSERT) replace pairs into smaller operations.
        This helps preserve granular edits (e.g., delete prefix / insert new actor)
        rather than full paragraph deletions+insertions.
        """
        if not diffs:
            return diffs

        before_ops = len(diffs)
        refined_pairs = 0
        skipped_too_granular = 0
        max_local_ops_observed = 0
        out: List[Tuple[int, str]] = []

        def _coalesce(adj: List[Tuple[int, str]]) -> List[Tuple[int, str]]:
            merged: List[Tuple[int, str]] = []
            for t, s in adj:
                if not s:
                    continue
                if merged and merged[-1][0] == t:
                    merged[-1] = (t, merged[-1][1] + s)
                else:
                    merged.append((t, s))
            return merged

        # Keep refinement "not too granular" to avoid exploding op counts.
        MAX_LOCAL_OPS = 40

        i = 0
        while i < len(diffs):
            op, text = diffs[i]
            if (
                op == self.DIFF_DELETE
                and i + 1 < len(diffs)
                and diffs[i + 1][0] == self.DIFF_INSERT
            ):
                del_text = text or ""
                ins_text = diffs[i + 1][1] or ""

                # Only refine when both sides are meaningfully large.
                if len(del_text) >= 60 and len(ins_text) >= 60:
                    try:
                        # Prefer word-based diffs here (much less "too granular" than char-level).
                        local = self._calculate_word_based_diffs(del_text, ins_text)
                        local = _coalesce(local)
                        max_local_ops_observed = max(max_local_ops_observed, len(local))

                        # Only accept refinement if it increases granularity, but not excessively.
                        if 2 < len(local) <= MAX_LOCAL_OPS:
                            out.extend(local)
                            refined_pairs += 1
                            i += 2
                            continue
                        if len(local) > MAX_LOCAL_OPS:
                            skipped_too_granular += 1
                    except Exception:
                        # Fall back to original pair
                        pass

            out.append((op, text))
            i += 1

        return out
    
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
    
    def _annotate_operations_with_paragraphs(
        self,
        chunked_diffs: List[Tuple[int, str]],
        para_breaks_normalized: List[int],
        normalized_processed: str,
        para_structures_normalized: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Dict]:
        """
        Annotate operations with paragraph metadata.
        
        Tracks position in normalized processed text and marks INSERT operations
        that should create new paragraphs based on paragraph break positions.
        
        Args:
            chunked_diffs: List of (diff_type, text) tuples
            para_breaks_normalized: List of paragraph break positions in normalized text
            normalized_processed: The normalized processed text (for position tracking)
            
        Returns:
            List of operation dictionaries with paragraph metadata
        """
        operations: List[Dict[str, Any]] = []
        processed_pos = 0  # Track position in normalized processed text

        # Helper: given a normalized break position, find its structure and list_level
        def _get_structure_for_break(break_pos: int) -> Tuple[Optional[str], Optional[int]]:
            if not para_structures_normalized:
                return (None, None)
            for meta in para_structures_normalized:
                if meta.get("normalized_pos") == break_pos:
                    return (meta.get("structure"), meta.get("list_level"))
            return (None, None)

        # Helper: find nearest break (within a small window) and return its structure and list_level
        def _get_structure_near_position(pos: int, window: int = 3) -> Tuple[Optional[str], Optional[int]]:
            if not para_structures_normalized:
                return (None, None)
            nearest_meta = None
            nearest_dist = None
            for meta in para_structures_normalized:
                bpos = meta.get("normalized_pos")
                if bpos is None:
                    continue
                dist = abs(pos - bpos)
                if dist <= window and (nearest_dist is None or dist < nearest_dist):
                    nearest_meta = meta
                    nearest_dist = dist
            if nearest_meta:
                return (nearest_meta.get("structure"), nearest_meta.get("list_level"))
            return (None, None)
        
        for op_type, text in chunked_diffs:
            op: Dict[str, Any] = {
                "type": op_type,
                "text": text,
                "shouldCreateParagraph": False,
                # targetStructure indicates what the NEW paragraph should be:
                # - 'para'  => plain paragraph (no list)
                # - 'list'  => list item (keep list formatting)
                # This guides the editor to apply Shift+Tab / Tab equivalents.
                "targetStructure": None,
                # targetListLevel: When targetStructure is 'list', this indicates the desired list level (1-based)
                "targetListLevel": None,
            }
            
            if op_type == self.DIFF_INSERT:
                # CRITICAL FIX: Check if INSERT spans a paragraph boundary in processed text
                # diff-match-patch can create INSERT operations that span multiple paragraphs
                # We need to split these at paragraph boundaries
                
                insert_start = processed_pos
                insert_end = processed_pos + len(text)
                
                # Find paragraph breaks that fall within this INSERT operation
                breaks_within_insert = [
                    break_pos for break_pos in para_breaks_normalized
                    if insert_start < break_pos < insert_end
                ]

                if breaks_within_insert:
                    # INSERT spans one or more paragraph boundaries - split it
                    logger.debug(f"INSERT spans paragraph boundary(ies) - splitting at {breaks_within_insert}, text: '{text[:50]}...'")
                    # Split at the first paragraph boundary
                    # KEYSTROKE STRATEGY: Find the nearest natural break point for splitting
                    # This ensures we split at linguistic boundaries (sentence endings, punctuation, whitespace)
                    # rather than arbitrary character positions
                    first_break = breaks_within_insert[0]
                    split_pos = first_break - insert_start
                    
                    # Search window: look for natural break points near the paragraph boundary
                    # Use a reasonable window (20 chars before, 10 chars after) to find the best split point
                    search_start = max(0, split_pos - 20)
                    search_end = min(len(text), split_pos + 10)
                    
                    # Priority order for natural break points (higher priority = split after this)
                    # 1. Sentence endings (. ! ?) - complete thoughts, highest priority
                    # 2. Punctuation + whitespace (; : ,) - clauses/phrases
                    # 3. Whitespace boundaries - word boundaries
                    # 4. Fallback to exact position if no natural boundary found
                    
                    adjusted_split_pos = split_pos
                    found_break = False
                    
                    # Priority 1: Look for sentence endings (backward first, then forward)
                    # Sentence endings indicate complete thoughts - ideal split points
                    for i in range(split_pos, search_start - 1, -1):
                        if i < len(text) and text[i] in '.!?':
                            # Check if followed by whitespace (ensures it's a sentence ending, not abbreviation)
                            if i + 1 < len(text) and text[i + 1].isspace():
                                adjusted_split_pos = i + 1
                                found_break = True
                                break
                    
                    if not found_break:
                        # Look forward for sentence ending (within small window)
                        for i in range(split_pos, min(len(text), split_pos + 5)):
                            if i < len(text) and text[i] in '.!?':
                                if i + 1 < len(text) and text[i + 1].isspace():
                                    adjusted_split_pos = i + 1
                                    found_break = True
                                    break
                    
                    # Priority 2: If no sentence ending, look for punctuation + whitespace
                    if not found_break:
                        for i in range(split_pos, search_start - 1, -1):
                            if i < len(text) and text[i] in ';:,':
                                # Check if followed by whitespace
                                if i + 1 < len(text) and text[i + 1].isspace():
                                    adjusted_split_pos = i + 1
                                    found_break = True
                                    break
                    
                    # Priority 3: If no punctuation, look for whitespace boundaries
                    if not found_break:
                        # Look backward for whitespace (prefer keeping words together)
                        for i in range(split_pos, search_start - 1, -1):
                            if i < len(text) and text[i].isspace():
                                adjusted_split_pos = i + 1
                                found_break = True
                                break
                    
                    # Priority 4: If still no break found, look forward for whitespace
                    if not found_break:
                        for i in range(split_pos, min(len(text), split_pos + 10)):
                            if i < len(text) and text[i].isspace():
                                adjusted_split_pos = i + 1
                                found_break = True
                                break
                    
                    # If no natural break found, use exact position (fallback)
                    # This should be rare, but ensures we always have a valid split
                    # First part: continues current paragraph (includes period if found)
                    first_part = text[:adjusted_split_pos]
                    first_op: Dict[str, Any] = {
                        "type": self.DIFF_INSERT,
                        "text": first_part,
                        "shouldCreateParagraph": False,
                        "targetStructure": None,
                        "targetListLevel": None,
                    }
                    operations.append(first_op)
                    processed_pos += len(first_part)
                    
                    # Second part: starts new paragraph (starts after period)
                    second_part = text[adjusted_split_pos:]
                    target_struct, target_level = _get_structure_for_break(first_break)
                    second_op: Dict[str, Any] = {
                        "type": self.DIFF_INSERT,
                        "text": second_part,
                        "shouldCreateParagraph": True,  # Mark second part to create paragraph
                        "targetStructure": target_struct,
                        "targetListLevel": target_level,
                    }
                    operations.append(second_op)
                    processed_pos += len(second_part)
                    
                    # Skip the rest of the original INSERT processing
                    continue
                
                # No paragraph boundary within INSERT - check if it starts at a paragraph break
                should_create = False
                
                # Skip paragraph creation for trivial inserts (whitespace, single chars, punctuation)
                text_trimmed = text.strip()
                is_trivial_insert = (
                    len(text_trimmed) == 0 or  # Only whitespace
                    len(text_trimmed) <= 2 or  # Very short (like single space, comma, etc.)
                    (len(text_trimmed) <= 5 and not any(c.isalnum() for c in text_trimmed))  # Only punctuation
                )
                
                target_structure: Optional[str] = None
                target_level: Optional[int] = None

                if not is_trivial_insert:
                    # Check if processed_pos is at a paragraph break
                    # Use strict matching (within 3 chars) to avoid false positives
                    for break_pos in para_breaks_normalized:
                        # Check if insertion starts at or very close to a paragraph break
                        # processed_pos is the position BEFORE this INSERT
                        distance = abs(processed_pos - break_pos)
                        if distance <= 3:
                            should_create = True
                            target_structure, target_level = _get_structure_for_break(break_pos)
                            logger.debug(
                                f"INSERT at pos {processed_pos} marked for paragraph "
                                f"(break at {break_pos}, distance {distance}, text: '{text[:50]}', "
                                f"targetStructure={target_structure}, targetListLevel={target_level})"
                            )
                            break

                op["shouldCreateParagraph"] = should_create
                if should_create and target_structure:
                    op["targetStructure"] = target_structure
                    if target_level is not None:
                        op["targetListLevel"] = target_level
                
                # Advance position in processed text for INSERT
                processed_pos += len(text)
                
            elif op_type == self.DIFF_EQUAL:
                # Advance position for EQUAL (text exists in both)
                processed_pos += len(text)
            # DELETE doesn't advance processed_pos (it's in original, not processed)
            
            operations.append(op)
        
        logger.debug(f"Annotated {len(operations)} operations, {sum(1 for op in operations if op.get('shouldCreateParagraph'))} should create paragraphs")
        
        return operations
    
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
    
    def _calculate_word_based_diffs(
        self,
        text1: str,
        text2: str
    ) -> List[Tuple[int, str]]:
        """
        Calculate diffs at word level when character-level diff fails.
        
        This method splits texts into words, diffs at word level using diff-match-patch,
        then reconstructs character-level diffs. This can find matches even when
        character-level similarity is very low.
        
        Args:
            text1: First text
            text2: Second text
            
        Returns:
            List of diff tuples at character level (reconstructed from word diffs)
        """
        import re
        
        # Split into words using regex - capture words and whitespace separately
        # This preserves the original text structure when reconstructing
        def split_preserving_spaces(text):
            # Split on word boundaries, keeping both words and spaces
            parts = re.split(r'(\s+)', text)
            # Filter out empty strings and combine consecutive non-space parts
            tokens = []
            for part in parts:
                if part:
                    tokens.append(part)
            return tokens
        
        tokens1 = split_preserving_spaces(text1)
        tokens2 = split_preserving_spaces(text2)
        
        # Create word-level strings (join tokens with special separator)
        # Use a separator that won't appear in normal text
        separator = '\u0001\u0002'  # Two control characters unlikely to appear together
        word_text1 = separator.join(tokens1)
        word_text2 = separator.join(tokens2)
        
        # Diff at word level with timeout
        word_diffs = self.dmp.diff_main(word_text1, word_text2)
        self.dmp.diff_cleanupSemantic(word_diffs)
        
        # Reconstruct character-level diffs from word-level diffs
        char_diffs = []
        for op_type, word_text in word_diffs:
            if not word_text:
                continue
            # Remove separators to get original text
            char_text = word_text.replace(separator, '')
            if char_text:
                char_diffs.append((op_type, char_text))
        
        return char_diffs


# Create singleton instance
_calculator = None

def get_calculator() -> TextChangeCalculator:
    """Get singleton instance of TextChangeCalculator"""
    global _calculator
    if _calculator is None:
        _calculator = TextChangeCalculator()
    return _calculator

