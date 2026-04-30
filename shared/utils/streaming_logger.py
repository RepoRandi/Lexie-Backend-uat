"""
Streaming Response Logger Utility

This module provides centralized logging for AI streaming responses.
Keeps vertexai_helper.py clean by moving all streaming output logging here.
"""

from typing import List, Dict, Optional
from shared.config.logger import get_logger

logger = get_logger(__name__)


def _safe_getattr(obj, name, default=None):
    """Safely get attribute from object, returning default if not found."""
    try:
        return getattr(obj, name)
    except Exception:
        return default


def log_streaming_completion(chunks_yielded: int, final_length: int) -> None:
    """
    Log streaming completion summary.
    
    Args:
        chunks_yielded: Total number of chunks yielded
        final_length: Final response length in characters
    """
    logger.info(f"[Streaming Chat Complete] Total chunks: {chunks_yielded} | Final response length: {final_length} chars")


def log_raw_ai_output(
    accumulated_text: str,
    thought_summaries: Optional[List[Dict]] = None,
    accumulated_thoughts: Optional[str] = None
) -> None:
    """
    Log the complete raw AI output BEFORE citation processing.
    
    Args:
        accumulated_text: The complete accumulated text from the AI
        thought_summaries: List of thought summary dictionaries (optional)
        accumulated_thoughts: Full thoughts text (optional)
    """
    logger.info("=" * 80)
    logger.info("[BACKEND RAW AI OUTPUT - BEFORE CITATIONS]")
    logger.info("=" * 80)
    logger.info(accumulated_text)
    logger.info("=" * 80)
    logger.info(f"[BACKEND RAW AI OUTPUT] Total length: {len(accumulated_text)} characters")
    
    if thought_summaries and len(thought_summaries) > 0:
        logger.info(f"[BACKEND RAW AI OUTPUT] Thought summaries: {len(thought_summaries)}")
    
    if accumulated_thoughts:
        logger.info(f"[BACKEND RAW AI OUTPUT] Thoughts text length: {len(accumulated_thoughts)} characters")
    
    logger.info("=" * 80)


def log_final_ai_output(final_text: str, citations_added: bool = False) -> None:
    """
    Log the final AI output AFTER citation processing (only if citations were added).
    
    Args:
        final_text: The final text after citation processing
        citations_added: Whether citations were added (default: False)
    """
    if citations_added:
        logger.info("=" * 80)
        logger.info("[BACKEND FINAL AI OUTPUT - AFTER CITATIONS]")
        logger.info("=" * 80)
        logger.info(final_text)
        logger.info("=" * 80)
        logger.info(f"[BACKEND FINAL AI OUTPUT] Total length: {len(final_text)} characters (citations added)")
        logger.info("=" * 80)


def log_grounding_metadata(response) -> None:
    """
    Extract and log all grounding metadata from Google Search.
    
    Logs the following fields:
    - webSearchQueries[]: Search queries used
    - groundingChunks[]: Text snippets retrieved from sources
    - sourceFlaggingUris[]: URIs of source web pages
    - groundingSupports[]: Links between content and grounding chunks (for citations)
    
    Args:
        response: Response object from Vertex AI with candidates containing grounding_metadata
    """
    try:
        logger.info("=" * 80)
        logger.info("[DEBUG] Starting grounding metadata extraction")
        logger.info("=" * 80)
        
        if not response:
            logger.warning("[DEBUG] Response is None or empty")
            return
            
        if not _safe_getattr(response, 'candidates'):
            logger.warning("[DEBUG] Response has no candidates attribute")
            # Try to see what attributes the response has
            if response:
                response_attrs = [attr for attr in dir(response) if not attr.startswith('_')]
                logger.info(f"[DEBUG] Response attributes: {response_attrs}")
            return
            
        candidates = response.candidates
        if not candidates or len(candidates) == 0:
            logger.warning("[DEBUG] Response.candidates is empty")
            return
            
        candidate = candidates[0]
        logger.info(f"[DEBUG] Found candidate, checking for grounding metadata...")
        
        # Try multiple ways to access grounding metadata
        gm = None
        if hasattr(candidate, 'grounding_metadata'):
            gm = candidate.grounding_metadata
            logger.info("[DEBUG] Found grounding_metadata (snake_case)")
        elif hasattr(candidate, 'groundingMetadata'):
            gm = candidate.groundingMetadata
            logger.info("[DEBUG] Found groundingMetadata (camelCase)")
        else:
            # Log all candidate attributes for debugging
            candidate_attrs = [attr for attr in dir(candidate) if not attr.startswith('_')]
            logger.warning(f"[DEBUG] No grounding metadata found. Candidate attributes: {candidate_attrs}")
            return

        if not gm:
            logger.warning("[DEBUG] Grounding metadata object is None")
            return

        # Log all attributes on the grounding metadata object
        gm_attrs = [attr for attr in dir(gm) if not attr.startswith('_')]
        logger.info(f"[DEBUG] Grounding metadata attributes: {gm_attrs}")

        # Extract all grounding metadata fields - try multiple attribute name variations
        web_search_queries = []
        if hasattr(gm, 'web_search_queries'):
            web_search_queries = getattr(gm, 'web_search_queries', []) or []
        elif hasattr(gm, 'webSearchQueries'):
            web_search_queries = getattr(gm, 'webSearchQueries', []) or []
        logger.info(f"[DEBUG] Found {len(web_search_queries)} web search queries")

        grounding_chunks = []
        if hasattr(gm, 'grounding_chunks'):
            grounding_chunks = getattr(gm, 'grounding_chunks', []) or []
        elif hasattr(gm, 'groundingChunks'):
            grounding_chunks = getattr(gm, 'groundingChunks', []) or []
        logger.info(f"[DEBUG] Found {len(grounding_chunks)} grounding chunks")

        source_flagging_uris = []
        if hasattr(gm, 'source_flagging_uris'):
            source_flagging_uris = getattr(gm, 'source_flagging_uris', []) or []
        elif hasattr(gm, 'sourceFlaggingUris'):
            source_flagging_uris = getattr(gm, 'sourceFlaggingUris', []) or []
        logger.info(f"[DEBUG] Found {len(source_flagging_uris)} source flagging URIs")

        grounding_supports = []
        if hasattr(gm, 'grounding_supports'):
            grounding_supports = getattr(gm, 'grounding_supports', []) or []
        elif hasattr(gm, 'groundingSupports'):
            grounding_supports = getattr(gm, 'groundingSupports', []) or []
        logger.info(f"[DEBUG] Found {len(grounding_supports)} grounding supports")
        
        # Only log if we have any grounding data
        if not (web_search_queries or grounding_chunks or source_flagging_uris or grounding_supports):
            logger.warning("[DEBUG] No grounding data found in any field")
            logger.info("=" * 80)
            return
        
        # Start logging section
        logger.info("")
        logger.info("╔" + "═" * 78 + "╗")
        logger.info("║" + " " * 20 + "🔍 GOOGLE SEARCH GROUNDING METADATA" + " " * 20 + "║")
        logger.info("╚" + "═" * 78 + "╝")
        logger.info("")
        
        # 1. Web Search Queries
        if web_search_queries:
            logger.info("┌─ Web Search Queries ─────────────────────────────────────────────────────┐")
            for idx, query in enumerate(web_search_queries, 1):
                logger.info(f"│  [{idx}] {query}")
            logger.info("└──────────────────────────────────────────────────────────────────────────┘")
            logger.info("")
        
        # 2. Websites Crawled (Source List) - NEW SECTION
        if grounding_chunks:
            logger.info("┌─ Websites Crawled (Source List) ─────────────────────────────────────────┐")
            
            # Extract unique sites
            unique_sites = {}
            for chunk in grounding_chunks:
                web = _safe_getattr(chunk, 'web')
                if web:
                    uri = _safe_getattr(web, 'uri') or _safe_getattr(web, 'url')
                    title = _safe_getattr(web, 'title')
                    if uri:
                        # Use URI as key to ensure uniqueness
                        if uri not in unique_sites:
                            unique_sites[uri] = title
            
            # Log the unique sites
            if unique_sites:
                for idx, (uri, title) in enumerate(unique_sites.items(), 1):
                    logger.info(f"│  [{idx}] {title or 'Unknown Title'}")
                    logger.info(f"│      Link: {uri}")
            else:
                logger.info("│  (No web sources found in chunks)")
                
            logger.info("└──────────────────────────────────────────────────────────────────────────┘")
            logger.info("")

        # 3. Grounding Chunks (text snippets from sources)
        if grounding_chunks:
            logger.info("┌─ Grounding Chunks (Text Snippets from Sources) ──────────────────────────┐")
            for idx, chunk in enumerate(grounding_chunks, 1):
                logger.info(f"│")
                logger.info(f"│  Chunk [{idx}]:")
                
                # Check for web source
                web = _safe_getattr(chunk, 'web')
                if web:
                    uri = _safe_getattr(web, 'uri') or _safe_getattr(web, 'url')
                    title = _safe_getattr(web, 'title')
                    domain = _safe_getattr(web, 'domain')
                    
                    # Extract domain from URI if not provided
                    if not domain and uri:
                        try:
                            from urllib.parse import urlparse
                            parsed = urlparse(uri)
                            domain = parsed.netloc or uri
                        except:
                            domain = uri
                    
                    if title:
                        logger.info(f"│    Title: {title}")
                    if domain:
                        logger.info(f"│    Domain: {domain}")
                    if uri:
                        logger.info(f"│    URI: {uri}")
                    
                    # Check for chunk text/snippet
                    chunk_text = _safe_getattr(chunk, 'text') or _safe_getattr(chunk, 'chunk_text')
                    if chunk_text:
                        preview = chunk_text[:200] + "..." if len(chunk_text) > 200 else chunk_text
                        logger.info(f"│    Text Snippet: {preview}")
                
                # Check for retrieved context
                retrieved_context = _safe_getattr(chunk, 'retrieved_context') or _safe_getattr(chunk, 'retrievedContext')
                if retrieved_context:
                    doc_name = _safe_getattr(retrieved_context, 'document_name') or _safe_getattr(retrieved_context, 'documentName')
                    title = _safe_getattr(retrieved_context, 'title')
                    text = _safe_getattr(retrieved_context, 'text')
                    
                    logger.info(f"│    Type: Retrieved Context")
                    if title:
                        logger.info(f"│    Title: {title}")
                    if doc_name:
                        logger.info(f"│    Document: {doc_name}")
                    if text:
                        preview = text[:200] + "..." if len(text) > 200 else text
                        logger.info(f"│    Text: {preview}")
            
            logger.info("└──────────────────────────────────────────────────────────────────────────┘")
            logger.info("")
        
        # 3. Source Flagging URIs
        if source_flagging_uris:
            logger.info("┌─ Source Flagging URIs ──────────────────────────────────────────────────┐")
            unique_uris = list(set(source_flagging_uris))  # Remove duplicates
            for idx, uri in enumerate(unique_uris, 1):
                logger.info(f"│  [{idx}] {uri}")
            logger.info("└──────────────────────────────────────────────────────────────────────────┘")
            logger.info("")
        
        # 4. Grounding Supports (citation mappings)
        if grounding_supports:
            logger.info("┌─ Grounding Supports (Citation Mappings) ───────────────────────────────┐")
            for idx, support in enumerate(grounding_supports, 1):
                logger.info(f"│")
                logger.info(f"│  Support [{idx}]:")
                
                # Get segment information
                segment = _safe_getattr(support, 'segment')
                if segment:
                    start_idx = _safe_getattr(segment, 'start_index') or _safe_getattr(segment, 'startIndex')
                    end_idx = _safe_getattr(segment, 'end_index') or _safe_getattr(segment, 'endIndex')
                    seg_text = _safe_getattr(segment, 'text')
                    
                    if start_idx is not None and end_idx is not None:
                        logger.info(f"│    Text Position: [{start_idx}, {end_idx}]")
                    if seg_text:
                        preview = seg_text[:150] + "..." if len(seg_text) > 150 else seg_text
                        logger.info(f"│    Text: {preview}")
                
                # Get chunk indices
                chunk_indices = _safe_getattr(support, 'grounding_chunk_indices') or _safe_getattr(support, 'groundingChunkIndices') or []
                if chunk_indices:
                    logger.info(f"│    References Chunks: {list(chunk_indices)}")
                
                # Get confidence scores if available
                confidence = _safe_getattr(support, 'confidence_scores') or _safe_getattr(support, 'confidenceScores')
                if confidence:
                    logger.info(f"│    Confidence Scores: {confidence}")
            
            logger.info("└──────────────────────────────────────────────────────────────────────────┘")
            logger.info("")
        
        # Summary
        logger.info("┌─ Summary ──────────────────────────────────────────────────────────────────┐")
        logger.info(f"│  Search Queries: {len(web_search_queries)}")
        logger.info(f"│  Grounding Chunks: {len(grounding_chunks)}")
        logger.info(f"│  Source URIs: {len(source_flagging_uris)}")
        logger.info(f"│  Citation Mappings: {len(grounding_supports)}")
        logger.info("└──────────────────────────────────────────────────────────────────────────┘")
        logger.info("")
    except Exception as e:
        logger.warning(f"Failed to log grounding metadata: {e}", exc_info=True)
