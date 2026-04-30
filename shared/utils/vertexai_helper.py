#!/usr/bin/env python3
"""
Vertex AI Helper Module
Handles interactions with Google's Vertex AI service for chat, edit, and prompt refinement.
"""

import logging

from google import genai
from google.genai.types import (
    EnterpriseWebSearch,
    GenerateContentConfig,
    HarmBlockThreshold,
    HarmCategory,
    HttpOptions,
    SafetySetting,
    ThinkingConfig,
    Tool,
    UrlContext,
    GoogleSearch,
)
import re
import json
from shared.utils.system_prompts import SystemPrompts
from shared.utils.hyperparameters import hyperparameters
from shared.utils.error_messages import get_user_friendly_stream_error
from shared.config.env_config import GOOGLE_CLOUD_PROJECT, GOOGLE_CLOUD_LOCATION, GOOGLE_GENAI_USE_VERTEXAI
from shared.config.model_config import (
    CITATION_MODEL,
    DEFAULT_MODEL,
    DEFAULT_FALLBACK,
    SUPER_MODEL,
    TRANSLATE_MODEL,
)
from shared.utils.streaming_logger import log_streaming_completion, log_raw_ai_output, log_final_ai_output, log_grounding_metadata
from shared.memory.instructions import MEMORY_INSTRUCTION
from shared.memory.streaming_tags import (
    SAVE_MEMORY_OPEN_RE,
    parse_save_memory_attributes,
    strip_save_memory_blocks,
)
from shared.memory.acceptance import evaluate_memory_candidate, ttl_days_for_type

PROJECT_ID = GOOGLE_CLOUD_PROJECT
LOCATION = GOOGLE_CLOUD_LOCATION
USE_VERTEXAI = GOOGLE_GENAI_USE_VERTEXAI

PLACEHOLDER_THOUGHT_HEADER = "Determining next steps"

# Default helper messages when Gemini declines to answer
OUT_OF_SCOPE_HELPERS = {
    "legal": {
        "message": (
            "I have considered your request, but it sits outside Lexie's legal remit. "
            "Please restate your instructions with the legal objective or contract context you'd like me to address."
        ),
        "helper_key": "OUT_OF_SCOPE_LEGAL",
    },
}

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Initialize the client for single-model calls
client = genai.Client(
    project=PROJECT_ID,
    location=LOCATION,
    vertexai=USE_VERTEXAI,
    http_options=HttpOptions(api_version="v1"),
    # http_options=HttpOptions(api_version="v1beta1"), # when URL context is no longer experimental
)

# Initialize system prompts manager
system_prompts = SystemPrompts()

# Safety settings for content generation
safety_settings = [
    SafetySetting(
        category=HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
        threshold=HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
    ),
    SafetySetting(
        category=HarmCategory.HARM_CATEGORY_HARASSMENT,
        threshold=HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
    ),
    SafetySetting(
        category=HarmCategory.HARM_CATEGORY_HATE_SPEECH,
        threshold=HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
    ),
    SafetySetting(
        category=HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
        threshold=HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
    ),
]

def _resolve_model(model_name: str) -> str:
    """Enforce Gemini 2.5-only policy and remap legacy 3.x names."""
    if not model_name:
        return DEFAULT_MODEL
    lower_name = model_name.lower()
    version_match = re.match(r"^gemini-(\d+(?:\.\d+)?)-", lower_name)
    if version_match:
        try:
            requested_version = float(version_match.group(1))
            if requested_version >= 3.0:
                if "flash" in lower_name:
                    logger.info("VertexAI: Remapping requested model %s -> gemini-2.5-flash", model_name)
                    return "gemini-2.5-flash"
                if "pro" in lower_name:
                    logger.info("VertexAI: Remapping requested model %s -> gemini-2.5-pro", model_name)
                    return "gemini-2.5-pro"
        except ValueError:
            pass
    return model_name


def _build_models_to_try(model_name: str) -> list[str]:
    """Single-model policy: always try exactly one resolved model."""
    return [_resolve_model(model_name)]

# Enterprise Web Search tool
enterprise_web_search_tool = Tool(enterprise_web_search=EnterpriseWebSearch())
# enterprise_web_search_tool = Tool(google_search=GoogleSearch())

# URL Context tool
url_context_tool = Tool(url_context=UrlContext())


def generate_content_simple_vertexai(prompt, model=None, temperature=0.1, max_output_tokens=8192, response_schema=None,
    response_mime_type=None):
    """
    Generate content from a single prompt using Vertex AI (no chat/edit system prompts or tools).
    Used by IPOS/trademark and other non-chat flows that need simple prompt -> text.
    """
    if model is None:
        model = DEFAULT_MODEL
    models_to_try = _build_models_to_try(model)
    messages = [{"role": "user", "parts": [{"text": prompt}]}]
    for m in models_to_try:
        try:
            response = _client_for_model_attempt(models_to_try, m).models.generate_content(
                model=m,
                contents=messages,
                config=GenerateContentConfig(
                    temperature=temperature,
                    candidate_count=1,
                    max_output_tokens=max_output_tokens,
                    safety_settings=safety_settings,
                    response_mime_type=response_mime_type,
                    response_schema=response_schema,
                ),
            )
            if response and response.text:
                return response.text.strip()
            if m != models_to_try[-1]:
                logger.warning("VertexAI: generate_content_simple empty response (model %s), trying fallback %s", m, models_to_try[-1])
                continue
            return ""
        except Exception as e:
            if m != models_to_try[-1]:
                logger.warning("VertexAI: generate_content_simple error %s, trying fallback %s", e, models_to_try[-1])
                continue
            raise RuntimeError(f"Error generating content: {e}") from e


def translate_to_english_vertexai(original_text: str, model: str | None = None, is_html: bool = False):
    """
    Translate document text to English using Vertex AI with a business/formatting-aware system prompt.
    Preserves markdown structure and conveys business terminology and tone.
    """
    if model is None:
        model = TRANSLATE_MODEL
    models_to_try = _build_models_to_try(model)
    system_instruction = system_prompts.get_translate_prompt()
    if is_html:
        system_instruction += "\nCRITICAL: The input text is structural HTML. DO NOT modify, translate, or remove any HTML tags, attributes, inline styles, or class names. ONLY translate the text content within the tags."
    messages = [{"role": "user", "parts": [{"text": (original_text or "").strip()}]}]
    for m in models_to_try:
        try:
            response = _client_for_model_attempt(models_to_try, m).models.generate_content(
                model=m,
                contents=messages,
                config=GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0.2,
                    candidate_count=1,
                    max_output_tokens=65536,
                    safety_settings=safety_settings,
                ),
            )
            if response and response.text:
                return response.text.strip()
            if m != models_to_try[-1]:
                logger.warning(
                    "VertexAI: translate_to_english empty response (model %s), trying fallback %s",
                    m,
                    models_to_try[-1],
                )
                continue
            return ""
        except Exception as e:
            if m != models_to_try[-1]:
                logger.warning(
                    "VertexAI: translate_to_english error %s, trying fallback %s",
                    e,
                    models_to_try[-1],
                )
                continue 
            logger.exception("Translation failed for model=%s", m)
            raise RuntimeError(f"{type(e).__name__}: {e}") from e


def _client_for_model_attempt(models_to_try, current_model):
    """Single-model policy: always use the standard client."""
    return client


def _safe_getattr(obj, name, default=None):
    try:
        return getattr(obj, name)
    except Exception:
        return default

def _extract_domain_name(uri):
    """
    Extract clean domain name from URI.
    Examples:
        https://www.example.com/path -> example.com
        https://docs.google.com/document -> docs.google.com
    """
    try:
        from urllib.parse import urlparse
        parsed = urlparse(uri)
        domain = parsed.netloc or uri
        # Remove 'www.' prefix if present
        if domain.startswith('www.'):
            domain = domain[4:]
        return domain
    except:
        return uri


def _fetch_page_title(uri: str, timeout_seconds: float = 2.0) -> str:
    """
    Fetch the HTML <title> of a page (same as browser tab title).
    Returns empty string on any failure or if title looks like a domain only.
    """
    if not uri or not uri.strip().startswith(('http://', 'https://')):
        return ''
    try:
        import urllib.request
        req = urllib.request.Request(
            uri,
            headers={'User-Agent': 'Mozilla/5.0 (compatible; LexieCitationBot/1.0)'}
        )
        with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
            raw = resp.read()
        # Decode; try utf-8 first
        try:
            html = raw.decode('utf-8', errors='replace')
        except Exception:
            html = raw.decode('latin-1', errors='replace')
        # Extract <title>...</title>
        m = re.search(r'<title[^>]*>\s*([^<]+?)\s*</title>', html, re.IGNORECASE | re.DOTALL)
        if not m:
            return ''
        title = m.group(1).strip()
        # Normalize whitespace
        title = re.sub(r'\s+', ' ', title)
        if len(title) > 200:
            title = title[:200].rstrip() + '…'
        # Reject if it looks like a bare domain (e.g. "example.com")
        if title and '.' in title and not any(c in title for c in ' \t\n'):
            domain_like = title.lower().replace('www.', '')
            if domain_like.replace('.', '').replace('-', '').isalnum():
                return ''
        return title or ''
    except Exception:
        return ''


def _extract_grounding_sources_from_candidate(candidate, max_sources=5):
    """
    Extract grounding source objects from a Gemini response candidate.
    Used when AI uses Google Search or URL context tools. Returns a list of
    {title, url, domain, favicon, snippet, index} for frontend display.
    """
    grounding_sources = []
    if not candidate:
        return grounding_sources
    try:
        gm = _safe_getattr(candidate, 'grounding_metadata') or _safe_getattr(candidate, 'groundingMetadata')
        if not gm:
            return grounding_sources
        chunks = _safe_getattr(gm, 'grounding_chunks') or _safe_getattr(gm, 'groundingChunks')
        if not chunks:
            return grounding_sources

        seen_urls = set()
        for chunk in chunks:
            if len(grounding_sources) >= max_sources:
                break
            web = _safe_getattr(chunk, 'web')
            if not web:
                continue
            uri = _safe_getattr(web, 'uri') or _safe_getattr(web, 'url') or ''
            if not uri or uri in seen_urls:
                continue
            seen_urls.add(uri)

            api_title = _safe_getattr(web, 'title') or ''
            page_title = _safe_getattr(web, 'page_title') or _safe_getattr(web, 'pageTitle') or ''
            document_title = _safe_getattr(web, 'document_title') or _safe_getattr(web, 'documentTitle') or ''
            name = _safe_getattr(web, 'name') or ''
            api_domain = _safe_getattr(web, 'domain') or ''

            real_domain = None
            if api_title and '.' in api_title and not api_title.startswith('http'):
                real_domain = api_title.strip()
            elif api_domain and 'vertexaisearch.cloud.google.com' not in api_domain:
                real_domain = api_domain
            else:
                real_domain = _extract_domain_name(uri) if uri else 'Unknown Source'

            retrieved = _safe_getattr(chunk, 'retrievedContext') or _safe_getattr(chunk, 'retrieved_context')
            context_title = (_safe_getattr(retrieved, 'title') or '') if retrieved else ''
            snippet = (_safe_getattr(retrieved, 'text') or '') if retrieved else ''
            if not snippet:
                snippet = _safe_getattr(chunk, 'text') or _safe_getattr(chunk, 'chunk_text') or ''

            actual_page_title = None
            if context_title and context_title != real_domain and len(context_title) > 2:
                actual_page_title = context_title
            elif page_title and page_title != real_domain and len(page_title) > 2:
                actual_page_title = page_title
            elif document_title and document_title != real_domain and len(document_title) > 2:
                actual_page_title = document_title
            elif name and name != real_domain and len(name) > 2:
                actual_page_title = name
            else:
                fetched = _fetch_page_title(uri)
                actual_page_title = fetched if fetched else (real_domain.split('.')[0].capitalize() if real_domain else 'Unknown')

            favicon = None
            if real_domain and real_domain != 'Unknown Source':
                clean_domain = real_domain.replace('www.', '').split('/')[0]
                favicon = f"https://www.google.com/s2/favicons?domain={clean_domain}&sz=32"

            grounding_sources.append({
                'title': actual_page_title,
                'url': uri,
                'domain': real_domain,
                'favicon': favicon,
                'snippet': (snippet[:200] if snippet else ''),
                'index': len(grounding_sources) + 1
            })
    except Exception as e:
        logger.debug(f"Could not extract grounding sources from candidate: {e}")
    return grounding_sources


def _dedupe_bracket_citations(text: str) -> str:
    """Collapse consecutive identical bracket citations so [1][1][1] becomes [1]."""
    if not text or not isinstance(text, str):
        return text
    return re.sub(r"(\[\s*(\d+)\s*\])(?:\s*\[\s*\2\s*\])*", r"\1", text)


def add_citations(response) -> str:
    """Insert inline superscript citation numbers into the response text using grounding metadata.

    Format: appends superscript numbers (e.g., ¹, ², ³) after supported segments.
    Multiple citations are separated by superscript comma ⸴ with no spaces (e.g., ¹⸴²⸴³).
    The actual source details are displayed separately in the frontend sources card.
    Falls back to plain response.text if metadata unavailable.
    
    This version includes deduplication to prevent multiple citations at the same position
    and ensures citations appear after sentence-ending punctuation (. ! ?), not in the middle of sentences.
    """
    try:
        base_text = _safe_getattr(response, 'text') or ''
        candidates = _safe_getattr(response, 'candidates')
        if not base_text or not candidates:
            return base_text

        gm = _safe_getattr(candidates[0], 'grounding_metadata')
        if not gm:
            return base_text

        supports = _safe_getattr(gm, 'grounding_supports') or _safe_getattr(gm, 'groundingSupports') or []
        chunks = _safe_getattr(gm, 'grounding_chunks') or _safe_getattr(gm, 'groundingChunks') or []
        if not supports or not chunks:
            return base_text

        # Unicode superscript digits mapping
        SUPERSCRIPT_MAP = {
            '0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴',
            '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸', '9': '⁹'
        }
        
        def to_superscript(num: int) -> str:
            """Convert number to superscript unicode characters."""
            return ''.join(SUPERSCRIPT_MAP.get(d, d) for d in str(num))

        SENTENCE_END_CHARS = '.!?'

        def _is_list_number_period(t: str, period_index: int) -> bool:
            """True if the period at period_index is part of list numbering (e.g. '1.' or '2.')."""
            if period_index < 0 or period_index >= len(t) or t[period_index] != '.':
                return False
            j = period_index - 1
            while j >= 0 and t[j] in ' \t':
                j -= 1
            return j >= 0 and t[j].isdigit()

        def find_sentence_end_for_citation(text: str, position: int) -> int:
            """Find where to insert a citation so it appears after sentence-ending punctuation.

            Skips periods that are list numbering (e.g. 1. 2.) so citations are not placed there.
            Returns the index where the citation should be inserted.
            """
            if position >= len(text):
                return len(text)
            # Already after a sentence end? (and not after a list number like "1.")
            if position > 0:
                prev = text[position - 1]
                if prev in '!?':
                    return position
                if prev == '.' and not _is_list_number_period(text, position - 1):
                    return position
            # Find next sentence-ending punctuation (skip list-number periods)
            for i in range(position, len(text)):
                if text[i] in '!?':
                    return i + 1
                if text[i] == '.' and not _is_list_number_period(text, i):
                    return i + 1
            return len(text)

        # Collect all citation positions with their indices
        # Use a dict to deduplicate: position -> set of citation indices
        citation_positions = {}
        
        for s in supports:
            seg = _safe_getattr(s, 'segment')
            end_index = _safe_getattr(seg, 'end_index') if seg else None
            if end_index is None:
                continue
            indices = _safe_getattr(s, 'grounding_chunk_indices') or _safe_getattr(s, 'groundingChunkIndices') or []
            if not indices:
                continue

            # Collect unique indices for this position
            for i in indices:
                try:
                    i_int = int(i)
                    if 0 <= i_int < len(chunks):
                        if end_index not in citation_positions:
                            citation_positions[end_index] = set()
                        citation_positions[end_index].add(i_int)
                except Exception:
                    continue

        # Sort positions in descending order to avoid index shifting when inserting
        sorted_positions = sorted(citation_positions.keys(), reverse=True)

        text = base_text
        for end_index in sorted_positions:
            indices = sorted(citation_positions[end_index])  # Sort indices for consistent ordering
            
            # Create superscript citation numbers
            citation_numbers = []
            for i_int in indices:
                # Add 1 to make it 1-indexed for users
                citation_numbers.append(to_superscript(i_int + 1))

            if citation_numbers:
                # Join multiple citations with superscript comma (⸴ U+2E34), no spaces (e.g., ¹⸴²⸴³)
                # Superscript comma keeps separators visually aligned with citation digits
                citation_string = '\u2e34'.join(citation_numbers)
                try:
                    # Find the next sentence end so citation appears after punctuation (. ! ?)
                    insertion_point = find_sentence_end_for_citation(text, end_index)
                    # Insert superscript number after the sentence-ending punctuation
                    text = text[:insertion_point] + citation_string + text[insertion_point:]
                except Exception:
                    # If slicing fails for any reason, skip this position
                    pass

        return text
    except Exception as e:
        logger.warning(f"Failed to add citations: {e}")
        return _safe_getattr(response, 'text') or ''


def _get_out_of_scope_payload(domain_use_case: str):
    if not domain_use_case:
        return None
    return OUT_OF_SCOPE_HELPERS.get((domain_use_case or "").lower())


def _get_out_of_scope_message(domain_use_case: str):
    """
    Return a professional helper response when the model withholds output for a given domain.
    Currently ensures legal mode always returns a graceful decline instead of surfacing API errors.
    """
    payload = _get_out_of_scope_payload(domain_use_case)
    if not payload:
        return None
    return payload.get("message")


def _get_out_of_scope_helper_key(domain_use_case: str):
    payload = _get_out_of_scope_payload(domain_use_case)
    if not payload:
        return None
    return payload.get("helper_key")


def chat_vertexai(
    messages,
    model=None,
    domain_use_case="general",
    user_memories=None,
    personalization_prompt=None,
    party_favorable_context=None,
):
    """
    Generate chat responses using Vertex AI with Gemini.
    
    Args:
        messages: List of message dictionaries
        model: Model to use (default from model_config; falls back per MODEL_FALLBACK if unreachable)
        domain_use_case: Domain for specialised prompts (default: general)
        user_memories: List of memory lines for system prompt (optional)
        personalization_prompt: Adaptive learning block (optional)
        party_favorable_context: Party-favorable mode context dict (optional)
    
    Returns:
        Generated response text
    """
    if model is None:
        model = DEFAULT_MODEL
    # Normalize and validate domain; accept common variants
    original_domain = (domain_use_case or "").strip()
    normalized = original_domain.lower()
    aliases = {
        "gen": "general",
        "general": "general",
        "ins": "insurance",
        "insurance": "insurance",
        "legal": "legal",
        "academia": "academia",
        "chinese_legal": "chinese_legal",
    }
    domain_use_case = aliases.get(normalized, normalized)
    if domain_use_case not in system_prompts.get_available_domains():
        logger.warning(f"Invalid domain '{original_domain}' (normalized='{domain_use_case}'). Falling back to 'general'.")
        domain_use_case = "general"
    
    logger.info(f"Domain Mode: '{domain_use_case.upper()}' activated")
    
    # Get dynamic hyperparameters
    temperature = hyperparameters.get_temperature(domain_use_case, "chat")
    google_search_enabled = hyperparameters.get_google_search_enabled(domain_use_case, "chat")
    
    # Configure tools based on Enterprise Web Search and URL Context settings
    # URL Context tool is always enabled for chat operations (except prompt refinement)
    tools = []
    if google_search_enabled:
        tools.append(enterprise_web_search_tool)
    
    # Always add URL context tool for chat operations
    tools.append(url_context_tool)
    
    # Get system instruction (align with streaming chat)
    if party_favorable_context and isinstance(party_favorable_context, dict):
        domain_use_case = domain_use_case or "legal"
        system_instruction = system_prompts.get_party_favorable_chat_prompt(party_favorable_context)
    else:
        system_instruction = system_prompts.get_chat_prompt(domain_use_case)
    if user_memories and len(user_memories) > 0:
        memories_text = (
            "\n\n=== User Information (Remembered from Past Conversations) ===\n"
            + "\n".join([f"- {m}" for m in user_memories])
            + "\n\nRemember:\n- Use this information naturally to personalize your responses\n"
            "- Reference past conversations when relevant\n"
            "- Acknowledge when you're using remembered information (e.g., \"As a patent lawyer...\" or \"Since you prefer concise answers...\")\n"
            "- Maintain continuity across conversation sessions\n"
            "- Show that you \"remember\" the user and their preferences\n=== End User Information ==="
        )
        system_instruction += memories_text
    if personalization_prompt:
        system_instruction += personalization_prompt
    system_instruction += "\n" + MEMORY_INSTRUCTION
    
    logger.debug("--- System Prompt Debug ---")
    logger.debug(f"Mode: chat | Selected domain: '{domain_use_case}' | Model: {model}")
    logger.debug(f"Available domains: {system_prompts.get_available_domains()}")
    snippet = (system_instruction or "").splitlines()
    head = "\n".join(snippet[:8])
    logger.debug("System prompt (first 8 lines):\n" + head)
    logger.debug("--- End System Prompt Debug ---")
    
    logger.debug(f"Chat Debug - Domain: {domain_use_case}")
    logger.debug(f"Chat Debug - Temperature: {temperature}")
    logger.debug(f"Chat Debug - Enterprise Web Search: {'ON' if google_search_enabled else 'OFF'}")
    logger.debug(f"Chat Debug - Tools configured: {len(tools)} tools")
    
    models_to_try = _build_models_to_try(model)
    last_error = None
    for m in models_to_try:
        try:
            logger.info(f"VertexAI: Calling Gemini API with {len(messages)} messages. Model: {m}, Domain: {domain_use_case}")
            response = _client_for_model_attempt(models_to_try, m).models.generate_content(
                model=m, 
                contents=messages,
                config=GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=temperature,
                    candidate_count=1,
                    max_output_tokens=40000,
                    safety_settings=safety_settings,
                    thinking_config=ThinkingConfig(),
                    tools=tools,
                ),
            )
            
            logger.info(f"VertexAI: Response received. Text length: {len(response.text) if response.text else 0}")
            # Log grounding metadata when available
            log_grounding_metadata(response)
            
            # Check for safety filter blocks
            if hasattr(response, 'candidates') and response.candidates:
                candidate = response.candidates[0]
                if hasattr(candidate, 'finish_reason'):
                    logger.info(f"VertexAI: Finish reason: {candidate.finish_reason}")
                    if candidate.finish_reason == 'SAFETY':
                        logger.warning("VertexAI: Response blocked by safety filters")
                        return "I apologize, but I cannot generate this content due to safety restrictions. Please try rephrasing your request."
            
            if not response or not response.text:
                if m != models_to_try[-1]:
                    logger.warning("VertexAI: Empty response from Gemini API (model %s), trying fallback %s", m, models_to_try[-1])
                    continue
                helper_text = _get_out_of_scope_message(domain_use_case)
                if helper_text:
                    return helper_text
                return "I apologize, but I'm unable to generate a response at the moment. Please try again."
                
            # Return text with inline citations appended
            final_text = add_citations(response)
            final_text = strip_save_memory_blocks(final_text)
            final_text = _dedupe_bracket_citations(final_text)
            return final_text
            
        except Exception as e:
            last_error = e
            if m != models_to_try[-1]:
                logger.warning("VertexAI: Error with model %s: %s; trying fallback %s", m, e, models_to_try[-1])
                continue
            logger.error(f"VertexAI: Error calling Gemini API: {e}", exc_info=True)
            return f"I apologize, but I encountered an error: {str(e)}. Please try again."

def edit_vertexai(
    prompt,
    model=None,
    domain_use_case="general",
    user_memories=None,
    personalization_prompt=None,
    party_favorable_context=None,
):
    """
    Generate edited content using Vertex AI with Gemini.
    
    Args:
        prompt: User's editing prompt
        model: Model to use (default from model_config; falls back per MODEL_FALLBACK if unreachable)
        domain_use_case: Domain for specialised prompts (default: general)
        user_memories: List of memory lines for system prompt (optional)
        personalization_prompt: Adaptive learning block (optional)
        party_favorable_context: Party-favorable edit context dict (optional)
    
    Returns:
        Generated/edited content text
    """
    if model is None:
        model = DEFAULT_MODEL
    # Normalize and validate domain; accept common variants
    original_domain = (domain_use_case or "").strip()
    normalized = original_domain.lower()
    aliases = {
        "gen": "general",
        "general": "general",
        "ins": "insurance",
        "insurance": "insurance",
        "legal": "legal",
        "academia": "academia",
        "chinese_legal": "chinese_legal",
    }
    domain_use_case = aliases.get(normalized, normalized)
    if domain_use_case not in system_prompts.get_available_domains():
        logger.warning(f"Invalid domain '{original_domain}' (normalized='{domain_use_case}'). Falling back to 'general'.")
        domain_use_case = "general"
    
    if party_favorable_context and isinstance(party_favorable_context, dict):
        domain_use_case = domain_use_case or "legal"
        logger.info("Party-favorable edit mode activated (non-streaming)")
    
    logger.info(f"Domain Mode: '{domain_use_case.upper()}' activated")
    logger.info(f"Backend: Edit prompt received (first 200 chars): {prompt[:200]}...")
    
    # Get dynamic hyperparameters
    temperature = hyperparameters.get_temperature(domain_use_case, "edit")
    google_search_enabled = hyperparameters.get_google_search_enabled(domain_use_case, "edit")
    
    # Configure tools based on Enterprise Web Search and URL Context settings
    # URL Context tool is always enabled for edit operations (except prompt refinement)
    tools = []
    if google_search_enabled:
        tools.append(enterprise_web_search_tool)
    
    # Always add URL context tool for edit operations
    tools.append(url_context_tool)
    
    # Get system instruction (align with streaming edit)
    if party_favorable_context and isinstance(party_favorable_context, dict):
        system_instruction = system_prompts.get_party_favorable_edit_prompt(party_favorable_context)
    else:
        system_instruction = system_prompts.get_edit_prompt(domain_use_case)
    if user_memories and len(user_memories) > 0:
        memories_text = (
            "\n\n=== User Information (Remembered from Past Conversations) ===\n"
            + "\n".join([f"- {m}" for m in user_memories])
            + "\n\nRemember:\n- Use this information naturally to personalize your responses\n"
            "- Reference past conversations when relevant\n"
            "- Acknowledge when you're using remembered information\n=== End User Information ==="
        )
        system_instruction += memories_text
    if personalization_prompt:
        system_instruction += personalization_prompt
    system_instruction += "\n" + MEMORY_INSTRUCTION
    
    logger.debug("--- System Prompt Debug ---")
    logger.debug(f"Mode: edit | Selected domain: '{domain_use_case}' | Model: {model}")
    logger.debug(f"Available domains: {system_prompts.get_available_domains()}")
    snippet = (system_instruction or "").splitlines()
    head = "\n".join(snippet[:8])
    logger.debug("System prompt (first 8 lines):\n" + head)
    logger.debug("--- End System Prompt Debug ---")
    
    # Format the prompt into the message structure expected by the API
    messages = [{"role": "user", "parts": [{"text": prompt}]}]
    
    logger.debug(f"Edit Debug - Domain: {domain_use_case}")
    logger.debug(f"Edit Debug - Temperature: {temperature}")
    logger.debug(f"Edit Debug - Google Search: {'ON' if google_search_enabled else 'OFF'}")
    logger.debug(f"Edit Debug - Tools configured: {len(tools)} tools")
    
    models_to_try = _build_models_to_try(model)
    for m in models_to_try:
        try:
            response = _client_for_model_attempt(models_to_try, m).models.generate_content(
                model=m, 
                contents=messages,
                config=GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=temperature,
                    candidate_count=1,
                    max_output_tokens=50000,
                    safety_settings=safety_settings,
                    thinking_config=ThinkingConfig(),
                    tools=tools,
                ),
            )
            # Log grounding metadata
            log_grounding_metadata(response)
            if not response or not response.text:
                if m != models_to_try[-1]:
                    logger.warning("VertexAI: Empty response from Gemini API (edit, model %s), trying fallback %s", m, models_to_try[-1])
                    continue
                helper_text = _get_out_of_scope_message(domain_use_case)
                if helper_text:
                    return helper_text
                return ""
            final_text = add_citations(response)
            final_text = strip_save_memory_blocks(final_text)
            final_text = _dedupe_bracket_citations(final_text)
            return final_text
        except Exception as e:
            if m != models_to_try[-1]:
                logger.warning("VertexAI: Error with model %s (edit): %s; trying fallback %s", m, e, models_to_try[-1])
                continue
            raise


CLASSIFIER_MODEL = "gemini-2.5-flash"


def classify_user_intent_vertexai(
    chat_prompt_summary: str,
    edit_prompt_summary: str,
    user_query: str,
    document_title: str = "",
    cursor_selection: str = "",
) -> dict:
    """
    Classify user intent for routing: pure-chat (conversation only or edits to other files)
    vs mixed (edits to the open Word document). Uses Gemini 2.5 Flash for fast, low-latency classification.

    Returns:
        {"intent": "pure-chat" | "mixed"}
    """
    system_instruction = system_prompts.get_user_intent_classifier_prompt()
    parts = [
        "**Chat agent role (summary):**\n",
        (chat_prompt_summary or "").strip(),
        "\n\n**Edit agent role (summary):**\n",
        (edit_prompt_summary or "").strip(),
        "\n\n**User query:**\n",
        (user_query or "").strip(),
        "\n\n**Open Word document title:**\n",
        (document_title or "").strip() or "(none)",
    ]
    if (cursor_selection or "").strip():
        parts.extend(["\n\n**Current cursor selection in the open document:**\n", cursor_selection.strip()])
    user_content = "".join(parts)

    messages = [{"role": "user", "parts": [{"text": user_content}]}]
    try:
        response = client.models.generate_content(
            model=CLASSIFIER_MODEL,
            contents=messages,
            config=GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.0,
                candidate_count=1,
                max_output_tokens=64,
                safety_settings=safety_settings,
            ),
        )
        raw_output = response.text or ""
        logger.info("User intent classifier AI output: %s", raw_output)
        text = raw_output.strip().lower()
        if "mixed" in text:
            intent = "mixed"
        else:
            intent = "pure-chat"
        logger.info(f"User intent classified as: {intent}")
        return {"intent": intent}
    except Exception as e:
        logger.warning(f"User intent classification failed: {e}, defaulting to pure-chat")
        return {"intent": "pure-chat"}


# Inline summaries for classifier only (no routing; used for testing classifier quality).
_CHAT_SUMMARY_FOR_CLASSIFIER = (
    "Chat agent: Answers questions, provides analysis and explanations, and uses document context. "
    "Does not apply edits to the document. When the user wants changes to other/attached files only, this is chat."
)
_EDIT_SUMMARY_FOR_CLASSIFIER = (
    "Edit agent: Revises or drafts text in the currently open Word document. "
    "Use when the user wants amendments applied to the open Word document, including when using attached files as reference."
)


def classify_user_intent_for_routing(
    user_query: str,
    document_title: str = "",
    cursor_selection: str = "",
    domain_use_case: str = "general",
) -> dict:
    """
    Classify user intent (pure-chat vs mixed) for testing. No routing; returns {"intent": "pure-chat" | "mixed"}.
    """
    return classify_user_intent_vertexai(
        chat_prompt_summary=_CHAT_SUMMARY_FOR_CLASSIFIER,
        edit_prompt_summary=_EDIT_SUMMARY_FOR_CLASSIFIER,
        user_query=user_query,
        document_title=document_title or "",
        cursor_selection=cursor_selection or "",
    )


def _parse_thought_summaries_to_pairs(summaries_list, domain_use_case="general"):
    """
    Parse a list of thought summary strings into header-content pairs.
    
    The input format is expected to be: [header1, content1, header2, content2, ...]
    where headers are short titles and contents are detailed explanations.
    
    Includes validation: If a "header" is more than 11 words (or 20 chars for Chinese), 
    it's reclassified as content with a language-appropriate placeholder header.
    
    Args:
        summaries_list: List of strings, alternating between headers and content,
                        OR a single string that needs parsing
        domain_use_case: Domain to determine language for placeholder header
        
    Returns:
        List of dictionaries with structure:
        {
            "type": "header_content_pair",
            "header": "Header text",
            "content": "Content text"
        }
    """
    # Determine language based on domain
    is_chinese = domain_use_case == "chinese_legal"
    placeholder_header = PLACEHOLDER_THOUGHT_HEADER_CN if is_chinese else PLACEHOLDER_THOUGHT_HEADER
    max_header_length = 20 if is_chinese else 11  # Characters for Chinese, words for English
    
    pairs = []
    
    try:
        # If input is a list of strings (from semicolon-separated or other formats)
        if isinstance(summaries_list, list) and summaries_list:
            # Special case: If we only have one item and it's long text (no header-content structure)
            if len(summaries_list) == 1:
                text = summaries_list[0].strip()
                if text:
                    # Single text item - treat as content with placeholder header
                    pairs.append({
                        "type": "header_content_pair",
                        "header": placeholder_header,
                        "content": text
                    })
                    return pairs
            
            # Process in pairs: even indices are headers, odd indices are content
            for i in range(0, len(summaries_list), 2):
                # Strip markdown formatting (**, *, etc.) from header
                header = summaries_list[i].strip() if i < len(summaries_list) else ""
                if header:
                    # Remove markdown bold markers
                    header = header.replace('**', '').replace('*', '').strip()
                content = summaries_list[i + 1].strip() if (i + 1) < len(summaries_list) else ""
                
                # Validation: Check header length (words for English, chars for Chinese)
                if header:
                    if is_chinese:
                        header_length = len(header)
                    else:
                        header_length = len(header.split())
                    
                    if header_length > max_header_length:
                        # The "header" is actually content - treat as text with placeholder header
                        content = header + (" " + content if content else "")
                        header = placeholder_header
                    elif not content and header_length <= max_header_length:
                        # We have a valid short header but no content - that's fine
                        pass
                    
                    pairs.append({
                        "type": "header_content_pair",
                        "header": header,
                        "content": content  # May be empty if odd number of items
                    })
        # If input is a single string (semicolon-separated), split and process
        elif isinstance(summaries_list, str):
            parts = [s.strip() for s in summaries_list.split(';') if s.strip()]
            
            # Special case: If we only have one part (no semicolons), treat as content
            if len(parts) == 1:
                text = parts[0].strip()
                if text:
                    pairs.append({
                        "type": "header_content_pair",
                        "header": placeholder_header,
                        "content": text
                    })
                    return pairs
            
            # Process in pairs
            for i in range(0, len(parts), 2):
                # Strip markdown formatting (**, *, etc.) from header
                header = parts[i].strip() if i < len(parts) else ""
                if header:
                    # Remove markdown bold markers
                    header = header.replace('**', '').replace('*', '').strip()
                content = parts[i + 1].strip() if (i + 1) < len(parts) else ""
                
                # Validation: Check header length (words for English, chars for Chinese)
                if header:
                    if is_chinese:
                        header_length = len(header)
                    else:
                        header_length = len(header.split())
                    
                    if header_length > max_header_length:
                        # The "header" is actually content - treat as text with placeholder header
                        content = header + (" " + content if content else "")
                        header = placeholder_header
                    elif not content and header_length <= max_header_length:
                        # We have a valid short header but no content - that's fine
                        pass
                    
                    pairs.append({
                        "type": "header_content_pair",
                        "header": header,
                        "content": content
                    })
    except Exception as e:
        logger.warning(f"Failed to parse thought summaries to pairs: {e}")
    
    return pairs

def _extract_thought_summaries(response):
    """
    Extract thought summaries from Gemini's ThinkingConfig response.
    
    Returns structured header-content pairs according to the schema:
    [
        {
            "type": "header_content_pair",
            "header": "Header text",
            "content": "Content text"
        },
        ...
    ]
    
    Args:
        response: Gemini API response object
        
    Returns:
        Tuple of (thought_summaries: List[dict], thoughts_text: str)
        thought_summaries contains structured objects with header-content pairs
    """
    thought_summaries = []
    thoughts_text = ""
    
    try:
        if not response or not hasattr(response, 'candidates'):
            return thought_summaries, thoughts_text
        
        candidate = response.candidates[0]
        
        # Check for thinking_config in the response
        # ThinkingConfig provides thought summaries in the response metadata
        if hasattr(candidate, 'thinking_config') or hasattr(candidate, 'thinkingConfig'):
            thinking_config = getattr(candidate, 'thinking_config', None) or getattr(candidate, 'thinkingConfig', None)
            if thinking_config:
                # Extract thought summaries if available
                if hasattr(thinking_config, 'thought_summaries') or hasattr(thinking_config, 'thoughtSummaries'):
                    summaries = getattr(thinking_config, 'thought_summaries', []) or getattr(thinking_config, 'thoughtSummaries', [])
                    # Convert to structured pairs
                    thought_summaries = _parse_thought_summaries_to_pairs([str(s) for s in summaries] if summaries else [])
                
                # Extract full thinking text if available
                if hasattr(thinking_config, 'thoughts_text') or hasattr(thinking_config, 'thoughtsText'):
                    thoughts_text = getattr(thinking_config, 'thoughts_text', '') or getattr(thinking_config, 'thoughtsText', '') or ''
        
        # Also check for thought-related metadata in the response
        # Some models may return thinking in different structures
        if hasattr(candidate, 'content'):
            parts = getattr(candidate, 'content', {}).get('parts', []) if isinstance(getattr(candidate, 'content', None), dict) else []
            for part in parts:
                if hasattr(part, 'thinking') or (isinstance(part, dict) and 'thinking' in part):
                    thinking = getattr(part, 'thinking', None) or part.get('thinking', '') if isinstance(part, dict) else ''
                    if thinking:
                        thoughts_text = str(thinking)
        
        # Split thoughts_text into summaries if no summaries found but thoughts_text exists
        if not thought_summaries and thoughts_text:
            # Attempt to split by common delimiters and parse as pairs
            raw_summaries = []
            if '\\n\\n' in thoughts_text or '\n\n' in thoughts_text:
                raw_summaries = [t.strip() for t in thoughts_text.split('\n\n') if t.strip()]
            elif '\\n' in thoughts_text or '\n' in thoughts_text:
                raw_summaries = [t.strip() for t in thoughts_text.split('\n') if t.strip() and len(t.strip()) > 20]
            elif ';' in thoughts_text:
                # Handle semicolon-separated format
                raw_summaries = [t.strip() for t in thoughts_text.split(';') if t.strip()]
            
            # Parse raw summaries into structured pairs
            thought_summaries = _parse_thought_summaries_to_pairs(raw_summaries)
            
            # Limit pairs to reasonable number
            if len(thought_summaries) > 10:
                thought_summaries = thought_summaries[:10]
    
    except Exception as e:
        logger.warning(f"Failed to extract thought summaries: {e}")
    
    return thought_summaries, thoughts_text

def chat_vertexai_stream(messages, model=None, domain_use_case="general", user_memories=None, personalization_prompt=None, party_favorable_context=None, use_agent_prompt=False):
    """
    Generate streaming chat responses using Vertex AI with Gemini.
    
    Args:
        messages: List of message dictionaries
        model: Model to use (default from model_config; falls back per MODEL_FALLBACK if unreachable)
        domain_use_case: Domain for specialised prompts (default: general)
        user_memories: List of user memory strings (optional)
        personalization_prompt: Pre-formatted personalization context from usage patterns (optional)
        use_agent_prompt: If True, use agent system prompt and agent hyperparameters (chat equivalents).
            When True, thinking signifiers, streaming behaviour, and output format are identical to chat;
            the only difference is the system instruction text.
    
    Yields:
        Dictionary with keys: 'type' (str), 'content' (str), 'thoughtSummaries' (List[dict]), 'thoughtsText' (str), 'done' (bool)
        Types: 'text' (streaming text), 'thought' (thought summary), 'memory' (detected memory), 'done' (completion), 'error' (error)
    """
    if model is None:
        model = DEFAULT_MODEL
    logger.info("im using streaming")
    operation_type = "agent" if use_agent_prompt else "chat"
    # Party-favorable mode: use dedicated system prompt built from clarification context (chat only)
    if not use_agent_prompt and party_favorable_context and isinstance(party_favorable_context, dict):
        domain_use_case = domain_use_case or "legal"
        logger.info("Party-favorable chat mode activated (streaming)")
    # Normalize and validate domain
    original_domain = (domain_use_case or "").strip()
    normalized = original_domain.lower()
    aliases = {
        "gen": "general",
        "general": "general",
        "ins": "insurance",
        "insurance": "insurance",
        "legal": "legal",
        "academia": "academia",
        "chinese_legal": "chinese_legal",
    }
    domain_use_case = aliases.get(normalized, normalized)
    if domain_use_case not in system_prompts.get_available_domains():
        logger.warning(f"Invalid domain '{original_domain}'. Falling back to 'general'.")
        domain_use_case = "general"
    
    logger.info(f"Domain Mode: '{domain_use_case.upper()}' activated (streaming), operation={operation_type}")
    
    # Get dynamic hyperparameters (agent uses chat-equivalent settings)
    temperature = hyperparameters.get_temperature(domain_use_case, operation_type)
    google_search_enabled = hyperparameters.get_google_search_enabled(domain_use_case, operation_type)
    url_context_enabled = hyperparameters.get_url_context_enabled(domain_use_case, operation_type)
    
    # Configure tools based on Enterprise Web Search and URL Context settings
    tools = []
    if google_search_enabled:
        tools.append(enterprise_web_search_tool)
    
    if url_context_enabled:
        tools.append(url_context_tool)
    
    # Get system instruction (agent uses agent prompt; party-favorable overrides chat when context provided)
    if use_agent_prompt:
        system_instruction = system_prompts.get_agent_prompt(domain_use_case)
    elif party_favorable_context and isinstance(party_favorable_context, dict):
        system_instruction = system_prompts.get_party_favorable_chat_prompt(party_favorable_context)
    else:
        system_instruction = system_prompts.get_chat_prompt(domain_use_case)
    
    # Inject memories and memory instruction
    if user_memories and len(user_memories) > 0:
        memories_text = "\n\n=== User Information (Remembered from Past Conversations) ===\n" + "\n".join([f"- {m}" for m in user_memories]) + "\n\nRemember:\n- Use this information naturally to personalize your responses\n- Reference past conversations when relevant\n- Acknowledge when you're using remembered information (e.g., \"As a patent lawyer...\" or \"Since you prefer concise answers...\")\n- Maintain continuity across conversation sessions\n- Show that you \"remember\" the user and their preferences\n=== End User Information ==="
        system_instruction += memories_text
    
    # Inject adaptive personalization context (learned from usage patterns)
    if personalization_prompt:
        system_instruction += personalization_prompt
    
    system_instruction += "\n" + MEMORY_INSTRUCTION
    
    logger.info(f"VertexAI: Starting streaming chat with {len(messages)} messages. Model: {model}, Domain: {domain_use_case}")
    models_to_try = _build_models_to_try(model)
    last_error = None
    for current_model in models_to_try:
        try:
            response_stream = _client_for_model_attempt(models_to_try, current_model).models.generate_content_stream(
                model=current_model,
                contents=messages,
                config=GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=temperature,
                    candidate_count=1,
                    max_output_tokens=40000,
                    safety_settings=safety_settings,
                    thinking_config=ThinkingConfig(
                        include_thoughts=True  # Enable thought summaries
                    ),
                    tools=tools,
                ),
            )
            accumulated_text = ""
            accumulated_thoughts = ""
            thought_summaries = []
            last_thought_index = 0
            chunks_from_vertex = 0
            chunks_yielded = 0
            last_chunk_with_metadata = None
            grounding_sources = []  # Will hold extracted grounding sources for frontend
            # Buffer for memory tag detection
            memory_buffer = ""
            inside_memory_tag = False
            pending_memory_type = None
            pending_memory_scope = None
            last_chunk = None
            for chunk in response_stream:
                last_chunk = chunk
                chunks_from_vertex += 1
                if chunks_from_vertex <= 10:
                    logger.debug(f"Received chunk #{chunks_from_vertex} from Vertex AI stream")
                try:
                    # Process chunk according to Google's documentation pattern
                    if not chunk.candidates:
                        continue
                    candidate = chunk.candidates[0]
                    
                    # Track chunks that might have grounding metadata (usually the last one)
                    # Check for actual metadata content, not just attribute existence
                    if hasattr(candidate, 'grounding_metadata'):
                        gm = getattr(candidate, 'grounding_metadata', None)
                        if gm and (hasattr(gm, 'web_search_queries') or hasattr(gm, 'grounding_chunks')):
                            last_chunk_with_metadata = chunk
                    elif hasattr(candidate, 'groundingMetadata'):
                        gm = getattr(candidate, 'groundingMetadata', None)
                        if gm and (hasattr(gm, 'webSearchQueries') or hasattr(gm, 'groundingChunks')):
                            last_chunk_with_metadata = chunk
                    
                    if not hasattr(candidate, 'content') or not candidate.content:
                        continue
                    parts = candidate.content.parts
                    if not parts:
                        continue
                    # Process each part in the chunk
                    for part in parts:
                        # Check if this part contains thoughts (thinking process)
                        # Support both part.thought (bool) + part.text and nested part.thought.text (Gemini 3 / SDK variants)
                        is_thought = hasattr(part, 'thought') and part.thought
                        thought_text = ""
                        if is_thought:
                            thought_text = part.text if hasattr(part, 'text') and part.text else ""
                            if not thought_text and hasattr(part, 'thought') and hasattr(part.thought, 'text'):
                                thought_text = getattr(part.thought, 'text', '') or ''
                        if is_thought and thought_text:
                            accumulated_thoughts += thought_text
                            if accumulated_thoughts:
                                raw_summaries = []
                                if ';' in accumulated_thoughts:
                                    raw_summaries = [t.strip() for t in accumulated_thoughts.split(';') if t.strip()]
                                elif '\n\n' in accumulated_thoughts:
                                    raw_summaries = [t.strip() for t in accumulated_thoughts.split('\n\n') if t.strip() and len(t.strip()) > 20]
                                elif '\n' in accumulated_thoughts:
                                    raw_summaries = [t.strip() for t in accumulated_thoughts.split('\n') if t.strip() and len(t.strip()) > 20]
                                if raw_summaries:
                                    parsed_pairs = _parse_thought_summaries_to_pairs(raw_summaries, domain_use_case)
                                    for pair in parsed_pairs:
                                        if not any(existing.get('header') == pair.get('header') for existing in thought_summaries):
                                            thought_summaries.append(pair)
                                            yield {
                                                'type': 'thought',
                                                'header': pair.get('header', ''),
                                                'content': pair.get('content', ''),
                                                'index': len(thought_summaries) - 1,
                                                'thoughtSummaries': thought_summaries.copy(),
                                                'thoughtsText': accumulated_thoughts,
                                                'done': False
                                            }
                        elif hasattr(part, 'text') and part.text and not (hasattr(part, 'thought') and part.thought):
                            chunk_text = part.text
                            memory_buffer += chunk_text
                            chunk_to_yield = ""
                            while memory_buffer:
                                if inside_memory_tag:
                                    end_tag_match = re.search(r'</save_memory>', memory_buffer, re.IGNORECASE)
                                    if end_tag_match:
                                        memory_content = memory_buffer[:end_tag_match.start()].strip()
                                        memory_buffer = memory_buffer[end_tag_match.end():]
                                        inside_memory_tag = False
                                        if memory_content:
                                            decision = evaluate_memory_candidate(
                                                memory_content,
                                                memory_type=pending_memory_type,
                                                memory_scope=pending_memory_scope,
                                            )
                                            if decision.accepted:
                                                logger.info("Detected memory: %s", decision.content[:200])
                                                yield {
                                                    'type': 'memory',
                                                    'content': decision.content,
                                                    'memory_type': decision.memory_type,
                                                    'memory_scope': decision.memory_scope,
                                                    'ttl_days': ttl_days_for_type(decision.memory_type),
                                                    'done': False,
                                                }
                                            else:
                                                logger.info("Memory candidate rejected: %s", decision.reason)
                                        else:
                                            logger.warning("Empty memory tag detected, skipping")
                                        pending_memory_type = None
                                        pending_memory_scope = None
                                    else:
                                        break
                                else:
                                    start_tag_match = SAVE_MEMORY_OPEN_RE.search(memory_buffer)
                                    if start_tag_match:
                                        chunk_to_yield += memory_buffer[:start_tag_match.start()]
                                        attr_seg = start_tag_match.group(1)
                                        t_raw, s_raw = parse_save_memory_attributes(attr_seg)
                                        pending_memory_type = t_raw or None
                                        pending_memory_scope = s_raw or None
                                        memory_buffer = memory_buffer[start_tag_match.end():]
                                        inside_memory_tag = True
                                    else:
                                        partial_pattern = r'<(?:s(?:a(?:v(?:e(?:_(?:m(?:e(?:m(?:o(?:r(?:y(?:>)?)?)?)?)?)?)?)?)?)?)?)?$'
                                        partial_match = re.search(partial_pattern, memory_buffer)
                                        if partial_match:
                                            chunk_to_yield += memory_buffer[:partial_match.start()]
                                            memory_buffer = memory_buffer[partial_match.start():]
                                            break
                                        else:
                                            chunk_to_yield += memory_buffer
                                            memory_buffer = ""
                            if chunk_to_yield:
                                accumulated_text += chunk_to_yield
                                chunks_yielded += 1
                                logger.info(f"[Streaming Chat Response Part #{chunks_yielded}] Chunk length: {len(chunk_to_yield)} chars | Accumulated: {len(accumulated_text)} chars | Preview: {chunk_to_yield[:100]}{'...' if len(chunk_to_yield) > 100 else ''}")
                                control_chars = [c for c in chunk_to_yield[:100] if ord(c) < 32 and c not in '\n\t\r']
                                if control_chars:
                                    logger.warning(f"Found control characters in chunk #{chunks_yielded}: {[ord(c) for c in control_chars]}")
                                yield {
                                    'type': 'text',
                                    'content': chunk_to_yield,
                                    'accumulated': accumulated_text,
                                    'thoughtSummaries': thought_summaries.copy(),
                                    'thoughtsText': accumulated_thoughts,
                                    'done': False
                                }
                except Exception as e:
                    logger.error(f"Error processing streaming chunk: {e}", exc_info=True)
                    continue
            # Log why the stream ended (helps debug "cutting out" with RAG)
            if last_chunk and last_chunk.candidates:
                c0 = last_chunk.candidates[0]
                fr = getattr(c0, "finish_reason", None) or getattr(c0, "finishReason", None)
                if fr is not None:
                    logger.info(f"Stream finished: finish_reason={fr}")
            # Fallback: fill thought_summaries from accumulated_thoughts or last chunk's thinking_config (Gemini 3 may not stream part.thought)
            if not thought_summaries and last_chunk and last_chunk.candidates:
                cand = last_chunk.candidates[0]
                tc = getattr(cand, "thinking_config", None) or getattr(cand, "thinkingConfig", None)
                if tc:
                    summaries = getattr(tc, "thought_summaries", None) or getattr(tc, "thoughtSummaries", None)
                    if summaries:
                        thought_summaries = _parse_thought_summaries_to_pairs([str(s) for s in summaries], domain_use_case)
                    if not thought_summaries:
                        tt = getattr(tc, "thoughts_text", None) or getattr(tc, "thoughtsText", None)
                        if tt:
                            accumulated_thoughts = (accumulated_thoughts or "") + "\n" + str(tt)
            if not thought_summaries and accumulated_thoughts and accumulated_thoughts.strip():
                raw = []
                if ";" in accumulated_thoughts:
                    raw = [t.strip() for t in accumulated_thoughts.split(";") if t.strip()]
                elif "\n\n" in accumulated_thoughts:
                    raw = [t.strip() for t in accumulated_thoughts.split("\n\n") if t.strip() and len(t.strip()) > 20]
                elif "\n" in accumulated_thoughts:
                    raw = [t.strip() for t in accumulated_thoughts.split("\n") if t.strip() and len(t.strip()) > 20]
                else:
                    raw = [accumulated_thoughts.strip()] if len(accumulated_thoughts.strip()) > 20 else []
                if raw:
                    thought_summaries = _parse_thought_summaries_to_pairs(raw, domain_use_case)
                    if len(thought_summaries) > 10:
                        thought_summaries = thought_summaries[:10]
            # Final response with citations (or helper fallback when the model abstains)
            final_text = accumulated_text
            used_helper_message = False
            helper_message_key = None
            if not final_text:
                helper_text = None
                if domain_use_case == "legal" and (thought_summaries or accumulated_thoughts or chunks_from_vertex > 0):
                    helper_text = _get_out_of_scope_message(domain_use_case)
                if helper_text:
                    final_text = helper_text
                    used_helper_message = True
                    helper_message_key = _get_out_of_scope_helper_key(domain_use_case)
                    logger.info("VertexAI: Using legal-domain helper message for out-of-scope request (no generated text).")
            if memory_buffer and not inside_memory_tag:
                accumulated_text += memory_buffer
                memory_buffer = ""
            if final_text:
                final_text = strip_save_memory_blocks(final_text)
                logger.info(f"[Streaming Chat Complete] Total chunks: {chunks_yielded} | Final response length: {len(final_text)} chars")
                class MockResponse:
                    def __init__(self, text, candidates=None):
                        self._text = text
                        self._candidates = candidates or []
                    @property
                    def text(self):
                        return self._text
                    @property
                    def candidates(self):
                        return self._candidates
                if not used_helper_message:
                    try:
                        # COMPREHENSIVE PAGE TITLE EXTRACTION
                        # This version checks EVERY possible location for the actual page title
                        seen_urls = set()
                        logger.info("=" * 80)
                        logger.info("🔍 GROUNDING SOURCES EXTRACTION - COMPREHENSIVE TITLE SEARCH")
                        logger.info("=" * 80)

                        if last_chunk_with_metadata:
                            logger.info("✓ last_chunk_with_metadata is available")
                            try:
                                candidate = last_chunk_with_metadata.candidates[0] if last_chunk_with_metadata.candidates else None
                                logger.info(f"✓ Candidate extracted: {candidate is not None}")
                                
                                if candidate:
                                    gm = _safe_getattr(candidate, 'grounding_metadata') or _safe_getattr(candidate, 'groundingMetadata')
                                    logger.info(f"✓ Grounding metadata found: {gm is not None}")
                                    
                                    if gm:
                                        chunks = _safe_getattr(gm, 'grounding_chunks') or _safe_getattr(gm, 'groundingChunks')
                                        
                                        if chunks:
                                            logger.info(f"📊 Found {len(chunks)} grounding chunks from Google Search")
                                            
                                            for idx, chunk in enumerate(chunks):
                                                logger.info(f"\n{'='*60}")
                                                logger.info(f"Processing Chunk [{idx + 1}]")
                                                logger.info(f"{'='*60}")
                                                
                                                web = _safe_getattr(chunk, 'web')
                                                
                                                if web:
                                                    # Extract ALL possible fields
                                                    uri = _safe_getattr(web, 'uri') or _safe_getattr(web, 'url') or ''
                                                    logger.info(f"uri: {uri[:100] if uri else 'None'}...")
                                                    
                                                    # Title fields (check EVERYTHING)
                                                    api_title = _safe_getattr(web, 'title') or ''
                                                    logger.info(f"web.title: {api_title}")
                                                    
                                                    page_title = _safe_getattr(web, 'page_title') or _safe_getattr(web, 'pageTitle') or ''
                                                    logger.info(f"web.page_title/pageTitle: {page_title}")
                                                    
                                                    document_title = _safe_getattr(web, 'document_title') or _safe_getattr(web, 'documentTitle') or ''
                                                    logger.info(f"web.document_title: {document_title}")
                                                    
                                                    name = _safe_getattr(web, 'name') or ''
                                                    logger.info(f"web.name: {name}")
                                                    
                                                    # Domain fields
                                                    api_domain = _safe_getattr(web, 'domain') or ''
                                                    logger.info(f"web.domain: {api_domain}")
                                                    
                                                    if not uri:
                                                        logger.warning(f"⚠️  Chunk [{idx + 1}] has no URI, skipping")
                                                        continue
                                                    
                                                    # Skip duplicates
                                                    if uri in seen_urls:
                                                        logger.info(f"⏭️  Chunk [{idx + 1}] is duplicate URL, skipping")
                                                        continue
                                                    seen_urls.add(uri)
                                                    
                                                    # Check retrievedContext for more title info
                                                    logger.info("\n--- Checking retrievedContext ---")
                                                    retrieved = _safe_getattr(chunk, 'retrievedContext') or _safe_getattr(chunk, 'retrieved_context')
                                                    context_title = ''
                                                    context_uri = ''
                                                    snippet = ''
                                                    
                                                    if retrieved:
                                                        context_title = _safe_getattr(retrieved, 'title') or ''
                                                        logger.info(f"retrievedContext.title: {context_title}")
                                                        
                                                        context_uri = _safe_getattr(retrieved, 'uri') or ''
                                                        logger.info(f"retrievedContext.uri: {context_uri}")
                                                        
                                                        snippet = _safe_getattr(retrieved, 'text') or ''
                                                        logger.info(f"retrievedContext.text (snippet): {snippet[:100]}..." if snippet else "None")
                                                    
                                                    # If no snippet from retrievedContext, try chunk.text
                                                    if not snippet:
                                                        snippet = _safe_getattr(chunk, 'text') or _safe_getattr(chunk, 'chunk_text') or ''
                                                    
                                                    # Determine the real domain (API returns it in web.title)
                                                    real_domain = None
                                                    if api_title and '.' in api_title and not api_title.startswith('http'):
                                                        real_domain = api_title.strip()
                                                    elif api_domain and 'vertexaisearch.cloud.google.com' not in api_domain:
                                                        real_domain = api_domain
                                                    else:
                                                        real_domain = _extract_domain_name(uri) if uri else 'Unknown Source'
                                                    
                                                    logger.info(f"Real domain: {real_domain}")
                                                    
                                                    # COMPREHENSIVE TITLE SEARCH - Check ALL possible locations
                                                    # Priority order for actual page title:
                                                    # 1. context_title (from retrievedContext.title)
                                                    # 2. page_title (from web.page_title)
                                                    # 3. document_title (from web.document_title)
                                                    # 4. name (from web.name)
                                                    # 5. Capitalized domain as fallback
                                                    
                                                    actual_page_title = None
                                                    
                                                    # Priority 1: retrievedContext.title
                                                    if context_title and context_title != real_domain and len(context_title) > 2:
                                                        actual_page_title = context_title
                                                        logger.info(f"✅ Using retrievedContext.title: {actual_page_title}")
                                                    
                                                    # Priority 2: web.page_title
                                                    elif page_title and page_title != real_domain and len(page_title) > 2:
                                                        actual_page_title = page_title
                                                        logger.info(f"✅ Using web.page_title: {actual_page_title}")
                                                    
                                                    # Priority 3: web.document_title
                                                    elif document_title and document_title != real_domain and len(document_title) > 2:
                                                        actual_page_title = document_title
                                                        logger.info(f"✅ Using web.document_title: {actual_page_title}")
                                                    
                                                    # Priority 4: web.name
                                                    elif name and name != real_domain and len(name) > 2:
                                                        actual_page_title = name
                                                        logger.info(f"✅ Using web.name: {actual_page_title}")
                                                    
                                                    # Priority 5: Fetch page <title> (tab-style name), then capitalized domain
                                                    else:
                                                        fetched_title = _fetch_page_title(uri)
                                                        if fetched_title:
                                                            actual_page_title = fetched_title
                                                            logger.info(f"✅ Using fetched page title: {actual_page_title[:60]}...")
                                                        else:
                                                            domain_name = real_domain.split('.')[0] if real_domain else 'Unknown'
                                                            actual_page_title = domain_name.capitalize()
                                                            logger.info(f"⚠️  No page title found, using capitalized domain: {actual_page_title}")
                                                    
                                                    # Generate favicon URL
                                                    favicon = None
                                                    if real_domain and real_domain != 'Unknown Source':
                                                        clean_domain = real_domain.replace('www.', '').split('/')[0]
                                                        favicon = f"https://www.google.com/s2/favicons?domain={clean_domain}&sz=32"
                                                    
                                                    # Create source object
                                                    source = {
                                                        'title': actual_page_title,
                                                        'url': uri,
                                                        'domain': real_domain,
                                                        'favicon': favicon,
                                                        'snippet': snippet[:200] if snippet else '',
                                                        'index': len(grounding_sources) + 1
                                                    }
                                                    
                                                    grounding_sources.append(source)
                                                    logger.info(f"\n✅ Source [{len(grounding_sources)}] FINAL:")
                                                    logger.info(f"   Title: {actual_page_title}")
                                                    logger.info(f"   Domain: {real_domain}")
                                                    logger.info(f"   URL: {uri[:80]}...")
                                            
                                            if grounding_sources:
                                                logger.info(f"\n{'='*60}")
                                                logger.info(f"✅ EXTRACTION COMPLETE: {len(grounding_sources)} sources")
                                                logger.info(f"{'='*60}")
                                        else:
                                            logger.warning("⚠️  No grounding chunks found in metadata")
                                    else:
                                        logger.warning("⚠️  Grounding metadata not found on candidate")
                                else:
                                    logger.warning("⚠️  No candidate found in last_chunk_with_metadata")
                                    
                            except Exception as e:
                                logger.error(f"❌ Exception during grounding sources extraction: {str(e)}", exc_info=True)
                        else:
                            logger.warning("⚠️  last_chunk_with_metadata is None - no grounding sources available")

                        logger.info("=" * 80)
                        logger.info(f"🔍 EXTRACTION END (Total: {len(grounding_sources)})")
                        logger.info("=" * 80)
                        
                        # Try to extract grounding metadata from the last chunk for Google Search logging
                        try:
                            if last_chunk_with_metadata:
                                log_grounding_metadata(last_chunk_with_metadata)
                        except Exception as e:
                            logger.debug(f"Could not extract grounding metadata from streaming response: {e}")
                        
                        # Use last_chunk_with_metadata if available, otherwise create empty mock
                        if last_chunk_with_metadata and hasattr(last_chunk_with_metadata, 'candidates'):
                            mock_response = MockResponse(final_text, last_chunk_with_metadata.candidates)
                        else:
                            mock_response = MockResponse(final_text)
                        final_text = add_citations(mock_response)
                    except Exception as citation_error:
                        logger.debug(f"VertexAI: Failed to add citations to streaming output: {citation_error}")
                final_text = _dedupe_bracket_citations(final_text)
                chunk_payload = {
                    'type': 'done',
                    'content': final_text,
                    'accumulated': final_text,
                    'thoughtSummaries': thought_summaries,
                    'thoughtsText': accumulated_thoughts,
                    'groundingSources': grounding_sources,
                    'done': True
                }
                if helper_message_key:
                    chunk_payload['helperMessageKey'] = helper_message_key
                yield chunk_payload
                break
            else:
                yield {'type': 'error', 'content': 'Empty response from AI', 'done': True}
        except Exception as e:
            last_error = e
            if current_model != models_to_try[-1]:
                logger.warning("VertexAI: Error in streaming chat with model %s: %s; trying fallback %s", current_model, e, models_to_try[-1])
                continue
            logger.error(f"VertexAI: Error in streaming chat: {e}", exc_info=True)
            friendly = get_user_friendly_stream_error(e)
            yield {
                'type': 'error',
                'content': friendly['content'],
                'done': True
            }

# def edit_vertexai_stream(prompt, model="gemini-2.5-flash", domain_use_case="general", user_memories=None, personalization_prompt=None, party_favorable_context=None):
#     """
#     Generate streaming edited content using Vertex AI with Gemini.
    
#     Args:
#         prompt: User's editing prompt
#         model: Model to use (default from model_config; falls back per MODEL_FALLBACK if unreachable)
#         domain_use_case: Domain for specialised prompts (default: general)
#         user_memories: List of user memory strings (optional)
#         personalization_prompt: Pre-formatted personalization context (optional)
    
#     Yields:
#         Dictionary with keys: 'type' (str), 'content' (str), 'thoughtSummaries' (List[dict]), 'thoughtsText' (str), 'done' (bool)
#         Types: 'text' (streaming text), 'thought' (thought summary), 'memory' (detected memory), 'done' (completion), 'error' (error)
#     """
#     # Normalize and validate domain
#     original_domain = (domain_use_case or "").strip()
#     normalized = original_domain.lower()
#     aliases = {
#         "gen": "general",
#         "general": "general",
#         "ins": "insurance",
#         "insurance": "insurance",
#         "legal": "legal",
#         "academia": "academia",
#         "chinese_legal": "chinese_legal",
#     }
#     domain_use_case = aliases.get(normalized, normalized)
#     if domain_use_case not in system_prompts.get_available_domains():
#         logger.warning(f"Invalid domain '{original_domain}'. Falling back to 'general'.")
#         domain_use_case = "general"
    
#     logger.info(f"Domain Mode: '{domain_use_case.upper()}' activated (streaming)")
    
#     # Party-favorable mode: use dedicated system prompt built from clarification context
#     if party_favorable_context and isinstance(party_favorable_context, dict):
#         domain_use_case = domain_use_case or "legal"
#         logger.info("Party-favorable edit mode activated (streaming)")
    
#     # Get dynamic hyperparameters
#     temperature = hyperparameters.get_temperature(domain_use_case, "edit")
#     google_search_enabled = hyperparameters.get_google_search_enabled(domain_use_case, "edit")
#     url_context_enabled = hyperparameters.get_url_context_enabled(domain_use_case, "chat")
    
#     # Configure tools based on Enterprise Web Search and URL Context settings
#     tools = []
#     if google_search_enabled:
#         tools.append(enterprise_web_search_tool)
    
#     if url_context_enabled:
#         tools.append(url_context_tool)
    
#     # Get system instruction (party-favorable overrides domain prompt when context provided)
#     if party_favorable_context and isinstance(party_favorable_context, dict):
#         system_instruction = system_prompts.get_party_favorable_edit_prompt(party_favorable_context)
#     else:
#         system_instruction = system_prompts.get_edit_prompt(domain_use_case)
    
#     # Inject memories and memory instruction (same as chat)
#     if user_memories and len(user_memories) > 0:
#         memories_text = "\n\n=== User Information (Remembered from Past Conversations) ===\n" + "\n".join([f"- {m}" for m in user_memories]) + "\n\nRemember:\n- Use this information naturally to personalize your responses\n- Reference past conversations when relevant\n- Acknowledge when you're using remembered information\n=== End User Information ==="
#         system_instruction += memories_text
#     if personalization_prompt:
#         system_instruction += personalization_prompt
#     system_instruction += "\n" + MEMORY_INSTRUCTION
    
#     # Format the prompt into the message structure
#     messages = [{"role": "user", "parts": [{"text": prompt}]}]
    
#     logger.info(f"VertexAI: Starting streaming edit with model: {model}")
#     models_to_try = [model] + ([MODEL_FALLBACK[model]] if model in MODEL_FALLBACK else [])
#     for current_model in models_to_try:
#         try:
#             response_stream = client.models.generate_content_stream(
#                 model=current_model,
#                 contents=messages,
#                 config=GenerateContentConfig(
#                     system_instruction=system_instruction,
#                     temperature=temperature,
#                     candidate_count=1,
#                     max_output_tokens=50000,
#                     safety_settings=safety_settings,
#                     thinking_config=ThinkingConfig(
#                         include_thoughts=True
#                     ),
#                     tools=tools,
#                 ),
#             )
#             accumulated_text = ""
#             accumulated_thoughts = ""
#             thought_summaries = []
#             last_thought_index = 0
#             chunks_yielded = 0
#             memory_buffer = ""
#             inside_memory_tag = False
#             for chunk in response_stream:
#                 try:
#                     # Process chunk according to Google's documentation pattern
#                     if not chunk.candidates:
#                         continue
#                     candidate = chunk.candidates[0]
#                     if not hasattr(candidate, 'content') or not candidate.content:
#                         continue
#                     parts = candidate.content.parts
#                     if not parts:
#                         continue
#                     for part in parts:
#                         if hasattr(part, 'thought') and part.thought:
#                             thought_text = part.text if hasattr(part, 'text') and part.text else ""
#                             if thought_text:
#                                 accumulated_thoughts += thought_text
#                                 if accumulated_thoughts:
#                                     raw_summaries = []
#                                     if ';' in accumulated_thoughts:
#                                         raw_summaries = [t.strip() for t in accumulated_thoughts.split(';') if t.strip()]
#                                     elif '\n\n' in accumulated_thoughts:
#                                         raw_summaries = [t.strip() for t in accumulated_thoughts.split('\n\n') if t.strip() and len(t.strip()) > 20]
#                                     elif '\n' in accumulated_thoughts:
#                                         raw_summaries = [t.strip() for t in accumulated_thoughts.split('\n') if t.strip() and len(t.strip()) > 20]
#                                     if raw_summaries:
#                                         parsed_pairs = _parse_thought_summaries_to_pairs(raw_summaries, domain_use_case)
#                                         for pair in parsed_pairs:
#                                             if not any(existing.get('header') == pair.get('header') for existing in thought_summaries):
#                                                 thought_summaries.append(pair)
#                                                 yield {
#                                                     'type': 'thought',
#                                                     'header': pair.get('header', ''),
#                                                     'content': pair.get('content', ''),
#                                                     'index': len(thought_summaries) - 1,
#                                                     'thoughtSummaries': thought_summaries.copy(),
#                                                     'thoughtsText': accumulated_thoughts,
#                                                     'done': False
#                                                 }
#                         elif hasattr(part, 'text') and part.text and not (hasattr(part, 'thought') and part.thought):
#                             chunk_text = part.text
#                             memory_buffer += chunk_text
#                             chunk_to_yield = ""
#                             partial_pattern = r'<(?:s(?:a(?:v(?:e(?:_(?:m(?:e(?:m(?:o(?:r(?:y(?:>)?)?)?)?)?)?)?)?)?)?)?)?$'
#                             while memory_buffer:
#                                 if inside_memory_tag:
#                                     end_tag_match = re.search(r'</save_memory>', memory_buffer)
#                                     if end_tag_match:
#                                         memory_content = memory_buffer[:end_tag_match.start()].strip()
#                                         if memory_content:
#                                             logger.info(f"Detected memory (edit): {memory_content}")
#                                             yield {'type': 'memory', 'content': memory_content, 'done': False}
#                                         memory_buffer = memory_buffer[end_tag_match.end():]
#                                         inside_memory_tag = False
#                                     else:
#                                         break
#                                 else:
#                                     start_tag_match = re.search(r'<save_memory>', memory_buffer)
#                                     if start_tag_match:
#                                         chunk_to_yield += memory_buffer[:start_tag_match.start()]
#                                         memory_buffer = memory_buffer[start_tag_match.end():]
#                                         inside_memory_tag = True
#                                     else:
#                                         partial_match = re.search(partial_pattern, memory_buffer)
#                                         if partial_match:
#                                             chunk_to_yield += memory_buffer[:partial_match.start()]
#                                             memory_buffer = memory_buffer[partial_match.start():]
#                                             break
#                                         else:
#                                             chunk_to_yield += memory_buffer
#                                             memory_buffer = ""
#                             if chunk_to_yield:
#                                 accumulated_text += chunk_to_yield
#                                 chunks_yielded += 1
#                                 logger.info(f"[Editor AI Output] Lexie's raw output (chunk #{chunks_yielded}) - Chunk length: {len(chunk_to_yield)} chars | Accumulated: {len(accumulated_text)} chars")
#                                 yield {
#                                     'type': 'text',
#                                     'content': chunk_to_yield,
#                                     'accumulated': accumulated_text,
#                                     'thoughtSummaries': thought_summaries.copy(),
#                                     'thoughtsText': accumulated_thoughts,
#                                     'done': False
#                                 }
#                 except Exception as e:
#                     logger.error(f"Error processing streaming chunk: {e}", exc_info=True)
#                     continue
#             # Process any remaining memory buffer (in case stream ended mid-tag)
#             if memory_buffer and not inside_memory_tag:
#                 accumulated_text += memory_buffer
#                 memory_buffer = ""
#             # Final response (or helper fallback when the model abstains)
#             final_text = accumulated_text
#             used_helper_message = False
#             helper_message_key = None
#             if not final_text:
#                 helper_text = None
#                 if domain_use_case == "legal" and (thought_summaries or accumulated_thoughts or chunks_yielded > 0):
#                     helper_text = _get_out_of_scope_message(domain_use_case)
#                 if helper_text:
#                     final_text = helper_text
#                     used_helper_message = True
#                     helper_message_key = _get_out_of_scope_helper_key(domain_use_case)
#                     logger.info("VertexAI: Using legal-domain helper message for out-of-scope edit request (no generated text).")
#             if final_text:
#                 final_text = re.sub(r'<save_memory>.*?</save_memory>', '', final_text, flags=re.DOTALL)
#                 logger.info(f"[Editor AI Output] Lexie's raw output (complete) - Total chunks: {chunks_yielded} | Final response length: {len(final_text)} chars | Preview: {final_text[:200]}{'...' if len(final_text) > 200 else ''}")
#                 class MockResponse:
#                     def __init__(self, text, candidates=None):
#                         self._text = text
#                         self._candidates = candidates or []
#                     @property
#                     def text(self):
#                         return self._text
#                     @property
#                     def candidates(self):
#                         return self._candidates
#                 if not used_helper_message:
#                     try:
#                         mock_response = MockResponse(final_text)
#                         final_text = add_citations(mock_response)
#                     except Exception as citation_error:
#                         logger.debug(f"VertexAI: Failed to add citations to streaming edit output: {citation_error}")
#                 chunk_payload = {
#                     'type': 'done',
#                     'content': final_text,
#                     'accumulated': final_text,
#                     'thoughtSummaries': thought_summaries,
#                     'thoughtsText': accumulated_thoughts,
#                     'done': True
#                 }
#                 if helper_message_key:
#                     chunk_payload['helperMessageKey'] = helper_message_key
#                 yield chunk_payload
#                 break
#             else:
#                 yield {'type': 'error', 'content': 'Empty response from AI', 'done': True}
#         except Exception as e:
#             if current_model != models_to_try[-1]:
#                 logger.warning("VertexAI: Error in streaming edit with model %s: %s; trying fallback %s", current_model, e, models_to_try[-1])
#                 continue
#             logger.error(f"VertexAI: Error in streaming edit: {e}", exc_info=True)
#             yield {
#                 'type': 'error',
#                 'content': f"I apologize, but I encountered an error: {str(e)}. Please try again.",
#                 'done': True
#             }


def agent_vertexai_stream(messages, model=None, domain_use_case="general", user_memories=None, personalization_prompt=None, party_favorable_context=None):
    """
    Agent route: identical to chat_vertexai_stream (thinking signifiers, streaming mode, output format).
    Only difference is the system prompt (get_agent_prompt). Used when user intent is classified as mixed.
    """
    return chat_vertexai_stream(
        messages,
        model=model,
        domain_use_case=domain_use_case,
        user_memories=user_memories,
        personalization_prompt=personalization_prompt,
        party_favorable_context=party_favorable_context,
        use_agent_prompt=True,
    )


def edit_vertexai_stream(prompt, model=None, domain_use_case="general", user_memories=None, personalization_prompt=None, party_favorable_context=None):
    """
    Generate streaming edited content using Vertex AI with Gemini.
    
    Args:
        prompt: User's editing prompt
        model: Model to use (default from model_config; falls back per MODEL_FALLBACK if unreachable)
        domain_use_case: Domain for specialised prompts (default: general)
        user_memories: List of user memory strings (optional)
        personalization_prompt: Pre-formatted personalization context (optional)
    
    Yields:
        Dictionary with keys: 'type' (str), 'content' (str), 'thoughtSummaries' (List[dict]), 'thoughtsText' (str), 'done' (bool)
        Types: 'text' (streaming text), 'thought' (thought summary), 'memory' (detected memory), 'done' (completion), 'error' (error)
    """
    if model is None:
        model = DEFAULT_MODEL
    # Normalize and validate domain
    original_domain = (domain_use_case or "").strip()
    normalized = original_domain.lower()
    aliases = {
        "gen": "general",
        "general": "general",
        "ins": "insurance",
        "insurance": "insurance",
        "legal": "legal",
        "academia": "academia",
        "chinese_legal": "chinese_legal",
    }
    domain_use_case = aliases.get(normalized, normalized)
    if domain_use_case not in system_prompts.get_available_domains():
        logger.warning(f"Invalid domain '{original_domain}'. Falling back to 'general'.")
        domain_use_case = "general"
    
    logger.info(f"Domain Mode: '{domain_use_case.upper()}' activated (streaming)")
    
    # Party-favorable mode: use dedicated system prompt built from clarification context
    if party_favorable_context and isinstance(party_favorable_context, dict):
        domain_use_case = domain_use_case or "legal"
        logger.info("Party-favorable edit mode activated (streaming)")
    
    # Get dynamic hyperparameters
    temperature = hyperparameters.get_temperature(domain_use_case, "edit")
    google_search_enabled = hyperparameters.get_google_search_enabled(domain_use_case, "edit")
    url_context_enabled = hyperparameters.get_url_context_enabled(domain_use_case, "chat")
    
    # Configure tools based on Enterprise Web Search and URL Context settings
    tools = []
    if google_search_enabled:
        tools.append(enterprise_web_search_tool)
    
    if url_context_enabled:
        tools.append(url_context_tool)
    
    # Get system instruction (party-favorable overrides domain prompt when context provided)
    if party_favorable_context and isinstance(party_favorable_context, dict):
        system_instruction = system_prompts.get_party_favorable_edit_prompt(party_favorable_context)
    else:
        system_instruction = system_prompts.get_edit_prompt(domain_use_case)
    
    # Inject memories and memory instruction (same as chat)
    if user_memories and len(user_memories) > 0:
        memories_text = "\n\n=== User Information (Remembered from Past Conversations) ===\n" + "\n".join([f"- {m}" for m in user_memories]) + "\n\nRemember:\n- Use this information naturally to personalize your responses\n- Reference past conversations when relevant\n- Acknowledge when you're using remembered information\n=== End User Information ==="
        system_instruction += memories_text
    if personalization_prompt:
        system_instruction += personalization_prompt
    system_instruction += "\n" + MEMORY_INSTRUCTION
    
    # Format the prompt into the message structure
    messages = [{"role": "user", "parts": [{"text": prompt}]}]
    
    logger.info(f"VertexAI: Starting streaming edit with model: {model}")
    models_to_try = _build_models_to_try(model)
    for current_model in models_to_try:
        try:
            response_stream = _client_for_model_attempt(models_to_try, current_model).models.generate_content_stream(
                model=current_model,
                contents=messages,
                config=GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=temperature,
                    candidate_count=1,
                    max_output_tokens=50000,
                    safety_settings=safety_settings,
                    thinking_config=ThinkingConfig(
                        include_thoughts=True
                    ),
                    tools=tools,
                ),
            )
            
            accumulated_text = ""
            accumulated_thoughts = ""
            thought_summaries = []
            last_thought_index = 0
            chunks_yielded = 0
            last_chunk_with_metadata = None
            grounding_sources = []  # Will hold extracted grounding sources for frontend
            memory_buffer = ""
            inside_memory_tag = False
            pending_memory_type = None
            pending_memory_scope = None
            
            for chunk in response_stream:
                try:
                    # Process chunk according to Google's documentation pattern
                    if not chunk.candidates:
                        continue
                    candidate = chunk.candidates[0]
                    
                    # Track chunks that might have grounding metadata (usually the last one)
                    # Check for actual metadata content, not just attribute existence
                    if hasattr(candidate, 'grounding_metadata'):
                        gm = getattr(candidate, 'grounding_metadata', None)
                        if gm and (hasattr(gm, 'web_search_queries') or hasattr(gm, 'grounding_chunks')):
                            last_chunk_with_metadata = chunk
                    elif hasattr(candidate, 'groundingMetadata'):
                        gm = getattr(candidate, 'groundingMetadata', None)
                        if gm and (hasattr(gm, 'webSearchQueries') or hasattr(gm, 'groundingChunks')):
                            last_chunk_with_metadata = chunk
                    
                    if not hasattr(candidate, 'content') or not candidate.content:
                        continue
                    parts = candidate.content.parts
                    if not parts:
                        continue
                    for part in parts:
                        if hasattr(part, 'thought') and part.thought:
                            thought_text = part.text if hasattr(part, 'text') and part.text else ""
                            if thought_text:
                                accumulated_thoughts += thought_text
                                if accumulated_thoughts:
                                    raw_summaries = []
                                    if ';' in accumulated_thoughts:
                                        raw_summaries = [t.strip() for t in accumulated_thoughts.split(';') if t.strip()]
                                    elif '\n\n' in accumulated_thoughts:
                                        raw_summaries = [t.strip() for t in accumulated_thoughts.split('\n\n') if t.strip() and len(t.strip()) > 20]
                                    elif '\n' in accumulated_thoughts:
                                        raw_summaries = [t.strip() for t in accumulated_thoughts.split('\n') if t.strip() and len(t.strip()) > 20]
                                    if raw_summaries:
                                        parsed_pairs = _parse_thought_summaries_to_pairs(raw_summaries, domain_use_case)
                                        for pair in parsed_pairs:
                                            if not any(existing.get('header') == pair.get('header') for existing in thought_summaries):
                                                thought_summaries.append(pair)
                                                yield {
                                                    'type': 'thought',
                                                    'header': pair.get('header', ''),
                                                    'content': pair.get('content', ''),
                                                    'index': len(thought_summaries) - 1,
                                                    'thoughtSummaries': thought_summaries.copy(),
                                                    'thoughtsText': accumulated_thoughts,
                                                    'done': False
                                                }
                        elif hasattr(part, 'text') and part.text and not (hasattr(part, 'thought') and part.thought):
                            chunk_text = part.text
                            memory_buffer += chunk_text
                            chunk_to_yield = ""
                            partial_pattern = r'<(?:s(?:a(?:v(?:e(?:_(?:m(?:e(?:m(?:o(?:r(?:y(?:>)?)?)?)?)?)?)?)?)?)?)?)?$'
                            while memory_buffer:
                                if inside_memory_tag:
                                    end_tag_match = re.search(r'</save_memory>', memory_buffer, re.IGNORECASE)
                                    if end_tag_match:
                                        memory_content = memory_buffer[:end_tag_match.start()].strip()
                                        memory_buffer = memory_buffer[end_tag_match.end():]
                                        inside_memory_tag = False
                                        if memory_content:
                                            decision = evaluate_memory_candidate(
                                                memory_content,
                                                memory_type=pending_memory_type,
                                                memory_scope=pending_memory_scope,
                                            )
                                            if decision.accepted:
                                                logger.info("Detected memory (edit): %s", decision.content[:200])
                                                yield {
                                                    'type': 'memory',
                                                    'content': decision.content,
                                                    'memory_type': decision.memory_type,
                                                    'memory_scope': decision.memory_scope,
                                                    'ttl_days': ttl_days_for_type(decision.memory_type),
                                                    'done': False,
                                                }
                                            else:
                                                logger.info("Memory candidate rejected (edit): %s", decision.reason)
                                        pending_memory_type = None
                                        pending_memory_scope = None
                                    else:
                                        break
                                else:
                                    start_tag_match = SAVE_MEMORY_OPEN_RE.search(memory_buffer)
                                    if start_tag_match:
                                        chunk_to_yield += memory_buffer[:start_tag_match.start()]
                                        attr_seg = start_tag_match.group(1)
                                        t_raw, s_raw = parse_save_memory_attributes(attr_seg)
                                        pending_memory_type = t_raw or None
                                        pending_memory_scope = s_raw or None
                                        memory_buffer = memory_buffer[start_tag_match.end():]
                                        inside_memory_tag = True
                                    else:
                                        partial_match = re.search(partial_pattern, memory_buffer)
                                        if partial_match:
                                            chunk_to_yield += memory_buffer[:partial_match.start()]
                                            memory_buffer = memory_buffer[partial_match.start():]
                                            break
                                        else:
                                            chunk_to_yield += memory_buffer
                                            memory_buffer = ""
                            if chunk_to_yield:
                                accumulated_text += chunk_to_yield
                                chunks_yielded += 1
                                logger.info(f"[Editor AI Output] Lexie's raw output (chunk #{chunks_yielded}) - Chunk length: {len(chunk_to_yield)} chars | Accumulated: {len(accumulated_text)} chars")
                                yield {
                                    'type': 'text',
                                    'content': chunk_to_yield,
                                    'accumulated': accumulated_text,
                                    'thoughtSummaries': thought_summaries.copy(),
                                    'thoughtsText': accumulated_thoughts,
                                    'done': False
                                }
                except Exception as e:
                    logger.error(f"Error processing streaming chunk: {e}", exc_info=True)
                    continue
            # Process any remaining memory buffer (in case stream ended mid-tag)
            if memory_buffer and not inside_memory_tag:
                accumulated_text += memory_buffer
                memory_buffer = ""
            # Final response (or helper fallback when the model abstains)
            final_text = accumulated_text
            used_helper_message = False
            helper_message_key = None
            if not final_text:
                helper_text = None
                if domain_use_case == "legal" and (thought_summaries or accumulated_thoughts or chunks_yielded > 0):
                    helper_text = _get_out_of_scope_message(domain_use_case)
                if helper_text:
                    final_text = helper_text
                    used_helper_message = True
                    helper_message_key = _get_out_of_scope_helper_key(domain_use_case)
                    logger.info("VertexAI: Using legal-domain helper message for out-of-scope edit request (no generated text).")
            if final_text:
                final_text = strip_save_memory_blocks(final_text)
                logger.info(f"[Editor AI Output] Lexie's raw output (complete) - Total chunks: {chunks_yielded} | Final response length: {len(final_text)} chars | Preview: {final_text[:200]}{'...' if len(final_text) > 200 else ''}")
                class MockResponse:
                    def __init__(self, text, candidates=None):
                        self._text = text
                        self._candidates = candidates or []
                    @property
                    def text(self):
                        return self._text
                    @property
                    def candidates(self):
                        return self._candidates
                if not used_helper_message:
                    try:
                        # COMPREHENSIVE PAGE TITLE EXTRACTION FOR EDIT
                        seen_urls = set()
                        logger.info("=" * 80)
                        logger.info("🔍 GROUNDING SOURCES EXTRACTION (EDIT) - COMPREHENSIVE TITLE SEARCH")
                        logger.info("=" * 80)

                        if last_chunk_with_metadata:
                            logger.info("✓ last_chunk_with_metadata is available (edit)")
                            try:
                                candidate = last_chunk_with_metadata.candidates[0] if last_chunk_with_metadata.candidates else None
                                
                                if candidate:
                                    gm = _safe_getattr(candidate, 'grounding_metadata') or _safe_getattr(candidate, 'groundingMetadata')
                                    
                                    if gm:
                                        chunks = _safe_getattr(gm, 'grounding_chunks') or _safe_getattr(gm, 'groundingChunks')
                                        
                                        if chunks:
                                            logger.info(f"📊 Found {len(chunks)} grounding chunks from Google Search (edit)")
                                            
                                            for idx, chunk in enumerate(chunks):
                                                web = _safe_getattr(chunk, 'web')
                                                
                                                if web:
                                                    uri = _safe_getattr(web, 'uri') or _safe_getattr(web, 'url') or ''
                                                    api_title = _safe_getattr(web, 'title') or ''
                                                    page_title = _safe_getattr(web, 'page_title') or _safe_getattr(web, 'pageTitle') or ''
                                                    document_title = _safe_getattr(web, 'document_title') or _safe_getattr(web, 'documentTitle') or ''
                                                    name = _safe_getattr(web, 'name') or ''
                                                    api_domain = _safe_getattr(web, 'domain') or ''
                                                    
                                                    if not uri:
                                                        continue
                                                    
                                                    if uri in seen_urls:
                                                        continue
                                                    seen_urls.add(uri)
                                                    
                                                    # Check retrievedContext for more title info
                                                    retrieved = _safe_getattr(chunk, 'retrievedContext') or _safe_getattr(chunk, 'retrieved_context')
                                                    context_title = ''
                                                    snippet = ''
                                                    
                                                    if retrieved:
                                                        context_title = _safe_getattr(retrieved, 'title') or ''
                                                        snippet = _safe_getattr(retrieved, 'text') or ''
                                                    
                                                    if not snippet:
                                                        snippet = _safe_getattr(chunk, 'text') or _safe_getattr(chunk, 'chunk_text') or ''
                                                    
                                                    # Determine the real domain
                                                    real_domain = None
                                                    if api_title and '.' in api_title and not api_title.startswith('http'):
                                                        real_domain = api_title.strip()
                                                    elif api_domain and 'vertexaisearch.cloud.google.com' not in api_domain:
                                                        real_domain = api_domain
                                                    else:
                                                        real_domain = _extract_domain_name(uri) if uri else 'Unknown Source'
                                                    
                                                    # COMPREHENSIVE TITLE SEARCH
                                                    actual_page_title = None
                                                    
                                                    if context_title and context_title != real_domain and len(context_title) > 2:
                                                        actual_page_title = context_title
                                                    elif page_title and page_title != real_domain and len(page_title) > 2:
                                                        actual_page_title = page_title
                                                    elif document_title and document_title != real_domain and len(document_title) > 2:
                                                        actual_page_title = document_title
                                                    elif name and name != real_domain and len(name) > 2:
                                                        actual_page_title = name
                                                    else:
                                                        fetched_title = _fetch_page_title(uri)
                                                        if fetched_title:
                                                            actual_page_title = fetched_title
                                                        else:
                                                            domain_name = real_domain.split('.')[0] if real_domain else 'Unknown'
                                                            actual_page_title = domain_name.capitalize()
                                                    
                                                    # Generate favicon URL
                                                    favicon = None
                                                    if real_domain and real_domain != 'Unknown Source':
                                                        clean_domain = real_domain.replace('www.', '').split('/')[0]
                                                        favicon = f"https://www.google.com/s2/favicons?domain={clean_domain}&sz=32"
                                                    
                                                    grounding_sources.append({
                                                        'title': actual_page_title,
                                                        'url': uri,
                                                        'domain': real_domain,
                                                        'favicon': favicon,
                                                        'snippet': snippet[:200] if snippet else '',
                                                        'index': len(grounding_sources) + 1
                                                    })
                                            
                                            if grounding_sources:
                                                logger.info(f"✅ EXTRACTION COMPLETE (edit): {len(grounding_sources)} sources")
                                    
                            except Exception as e:
                                logger.error(f"❌ Exception during grounding sources extraction (edit): {str(e)}", exc_info=True)
                        else:
                            logger.warning("⚠️  last_chunk_with_metadata is None (edit)")

                        logger.info(f"🔍 EXTRACTION END (edit) (Total: {len(grounding_sources)})")
                        
                        # Log grounding metadata
                        try:
                            if last_chunk_with_metadata:
                                log_grounding_metadata(last_chunk_with_metadata)
                        except Exception as e:
                            logger.debug(f"Could not extract grounding metadata from streaming edit response: {e}")
                        
                        # Use last_chunk_with_metadata if available, otherwise create empty mock
                        if last_chunk_with_metadata and hasattr(last_chunk_with_metadata, 'candidates'):
                            mock_response = MockResponse(final_text, last_chunk_with_metadata.candidates)
                        else:
                            mock_response = MockResponse(final_text)
                        final_text = add_citations(mock_response)
                    except Exception as citation_error:
                        logger.debug(f"VertexAI: Failed to add citations to streaming edit output: {citation_error}")
                final_text = _dedupe_bracket_citations(final_text)
                chunk_payload = {
                    'type': 'done',
                    'content': final_text,
                    'accumulated': final_text,
                    'thoughtSummaries': thought_summaries,
                    'thoughtsText': accumulated_thoughts,
                    'groundingSources': grounding_sources,
                    'done': True
                }
                if helper_message_key:
                    chunk_payload['helperMessageKey'] = helper_message_key
                yield chunk_payload
                break
            else:
                yield {'type': 'error', 'content': 'Empty response from AI', 'done': True}
        except Exception as e:
            if current_model != models_to_try[-1]:
                logger.warning("VertexAI: Error in streaming edit with model %s: %s; trying fallback %s", current_model, e, models_to_try[-1])
                continue
            logger.error(f"VertexAI: Error in streaming edit: {e}", exc_info=True)
            friendly = get_user_friendly_stream_error(e)
            yield {
                'type': 'error',
                'content': friendly['content'],
                'done': True
            }


def refine_prompt_vertexai(user_prompt, model=None):
    """
    Refine a user prompt using Gemini 3.1 Pro (preview); falls back to Gemini 2.5 Pro if unreachable.
    
    Args:
        user_prompt: The user's original prompt
        model: Model to use (default: gemini-2.5-pro)
    
    Returns:
        Refined prompt text
    """
    if model is None:
        model = SUPER_MODEL
    logger.info(f"VertexAI: Refining prompt with {model}. User prompt (first 200 chars): {user_prompt[:200]}...")
    system_instruction = system_prompts.get_prompt_refinement_prompt()
    messages = [{"role": "user", "parts": [{"text": user_prompt}]}]
    models_to_try = _build_models_to_try(model)
    for m in models_to_try:
        try:
            response = _client_for_model_attempt(models_to_try, m).models.generate_content(
                model=m,
                contents=messages,
                config=GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0.3,
                    candidate_count=1,
                    max_output_tokens=2000,
                    safety_settings=safety_settings,
                    thinking_config=ThinkingConfig(),
                    tools=[],
                ),
            )
            if response and response.text:
                return response.text
            if m != models_to_try[-1]:
                logger.warning("VertexAI: Empty response for prompt refinement (model %s), trying fallback %s", m, models_to_try[-1])
                continue
            return user_prompt
        except Exception as e:
            if m != models_to_try[-1]:
                logger.warning("VertexAI: Error refining prompt with model %s: %s; trying fallback %s", m, e, models_to_try[-1])
                continue
            logger.error(f"VertexAI: Error refining prompt: {e}", exc_info=True)
            return user_prompt
    return user_prompt

def check_definitions_vertexai(document_text, model=None):
    """
    Check definitions in a document using Vertex AI (Gemini 3.1 Pro preview; fallback to 2.5 Pro).
    
    Args:
        document_text: The full text of the legal document
        model: Model to use (default: gemini-2.5-pro)
    
    Returns:
        JSON string containing defined terms analysis
    """
    if model is None:
        model = SUPER_MODEL
    logger.info(f"VertexAI: Checking definitions with {model}. Doc length: {len(document_text)}")
    
    # Get the system instruction
    system_instruction = system_prompts.get_definitions_check_prompt()
    
    # Format the user prompt into the message structure
    messages = [{"role": "user", "parts": [{"text": document_text}]}]
    
    def _sanitize_json_text(text: str) -> str:
        if not text:
            return text
        return re.sub(r"[\x00-\x08\x0B\x0C\x0E-\x1F]", "", text)

    def _validate_definitions_schema(obj) -> bool:
        if not isinstance(obj, dict):
            return False
        for key in ["definedTerms", "unusedDefinedTerms", "undefinedTerms"]:
            if key not in obj or not isinstance(obj[key], list):
                return False
        # Light validation of item shapes
        for item in obj["definedTerms"]:
            if not isinstance(item, dict):
                return False
            for k in ["term", "definition", "definitionLocation"]:
                if k not in item:
                    return False
        for item in obj["unusedDefinedTerms"]:
            if not isinstance(item, dict):
                return False
            for k in ["term", "definition"]:
                if k not in item:
                    return False
        for item in obj["undefinedTerms"]:
            if not isinstance(item, dict):
                return False
            for k in ["term", "context"]:
                if k not in item:
                    return False
        return True

    def _normalize_definitions_result(raw_text: str):
        if not raw_text:
            return None
        cleaned = _sanitize_json_text(raw_text.strip())
        try:
            parsed = json.loads(cleaned)
            return parsed if _validate_definitions_schema(parsed) else None
        except Exception:
            match = re.search(r"\{[\s\S]*\}", cleaned)
            if match:
                try:
                    parsed = json.loads(_sanitize_json_text(match.group(0)))
                    return parsed if _validate_definitions_schema(parsed) else None
                except Exception:
                    return None
        return None

    def _repair_definitions_json(raw_text: str, repair_model: str):
        if not raw_text:
            return None
        repair_system_prompt = (
            "You are a JSON repair assistant. Your job is to fix and return a single valid JSON object "
            "that strictly matches this schema:\n"
            "{\n"
            "  \"definedTerms\": [\n"
            "    {\n"
            "      \"term\": string,\n"
            "      \"definition\": string,\n"
            "      \"definitionLocation\": string\n"
            "    }\n"
            "  ],\n"
            "  \"unusedDefinedTerms\": [\n"
            "    { \"term\": string, \"definition\": string }\n"
            "  ],\n"
            "  \"undefinedTerms\": [\n"
            "    { \"term\": string, \"context\": string }\n"
            "  ]\n"
            "}\n"
            "Output ONLY valid JSON. Do not include markdown, commentary, or extra text. "
            "Do NOT add isUsed, usageCount, or usages fields - those are added later by the frontend."
        )
        try:
            response = client.models.generate_content(
                model=repair_model,
                contents=[{"role": "user", "parts": [{"text": _sanitize_json_text(raw_text)}]}],
                config=GenerateContentConfig(
                    system_instruction=repair_system_prompt,
                    temperature=0.0,
                    candidate_count=1,
                    max_output_tokens=50000,  # Match main function token limit
                    safety_settings=safety_settings,
                    response_mime_type="application/json",
                    thinking_config=ThinkingConfig(),
                ),
            )
            if not response or not response.text:
                return None
            return _normalize_definitions_result(response.text)
        except Exception as e:
            logger.warning(f"VertexAI: JSON repair attempt failed: {e}")
            return None

    def _is_deadline_exceeded_error(exc: Exception) -> bool:
        text = str(exc or "").lower()
        return "deadline_exceeded" in text or "deadline expired" in text or "504" in text

    models_to_try = _build_models_to_try(model)
    for m in models_to_try:
        for attempt in range(2):
            try:
                response = _client_for_model_attempt(models_to_try, m).models.generate_content(
                    model=m,
                    contents=messages,
                    config=GenerateContentConfig(
                        system_instruction=system_instruction,
                        temperature=0.1,
                        candidate_count=1,
                        max_output_tokens=50000,
                        safety_settings=safety_settings,
                        response_mime_type="application/json",
                        thinking_config=ThinkingConfig(),
                    ),
                )
                if not response or not response.text:
                    raise RuntimeError(f"Empty response from definitions model {m}")
                raw_text = response.text.strip()
                raw_text = _sanitize_json_text(raw_text)
                parsed = _normalize_definitions_result(raw_text)
                if not parsed:
                    parsed = _repair_definitions_json(raw_text, m)
                if parsed:
                    return json.dumps(parsed)
                raise RuntimeError(f"Unparseable definitions response from model {m}")
            except Exception as e:
                is_last_attempt = attempt == 1
                if _is_deadline_exceeded_error(e) and not is_last_attempt:
                    logger.warning("VertexAI: Deadline exceeded for definitions (model %s). Retrying once.", m)
                    continue
                if m != models_to_try[-1]:
                    logger.warning("VertexAI: Error checking definitions with model %s: %s; trying fallback %s", m, e, models_to_try[-1])
                    continue
                logger.error(f"VertexAI: Error checking definitions: {e}", exc_info=True)
                raise RuntimeError(f"Definitions check failed for model {m}: {e}") from e
    raise RuntimeError("Definitions check failed: no model attempts succeeded")


def check_grammar_vertexai(document_text, model=None):
    """
    Check grammar, spelling, and syntax in a document using Vertex AI (Gemini 3.1 Pro preview; fallback to 2.5 Pro).

    Args:
        document_text: The full text of the document
        model: Model to use (default: gemini-2.5-pro)

    Returns:
        JSON string containing spellingIssues, syntaxIssues, grammarIssues
    """
    if model is None:
        model = SUPER_MODEL
    logger.info(f"VertexAI: Checking grammar with {model}. Doc length: {len(document_text)}")

    system_instruction = system_prompts.get_grammar_check_prompt()
    # Tell the model that line/paragraph breaks are preserved so it does not flag cross-line text as run-ons
    user_text = (
        "The document text below preserves line and paragraph breaks (newlines). "
        "Do not flag as syntax or grammar errors text that is correctly split across lines or paragraphs.\n\n"
        + document_text
    )
    messages = [{"role": "user", "parts": [{"text": user_text}]}]

    models_to_try = _build_models_to_try(model)
    for m in models_to_try:
        try:
            response = _client_for_model_attempt(models_to_try, m).models.generate_content(
                model=m,
                contents=messages,
                config=GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0.1,
                    candidate_count=1,
                    max_output_tokens=8192,
                    safety_settings=safety_settings,
                    response_mime_type="application/json",
                    thinking_config=ThinkingConfig(),
                ),
            )
            if response and response.text:
                return response.text
            if m != models_to_try[-1]:
                logger.warning("VertexAI: Empty response for grammar (model %s), trying fallback %s", m, models_to_try[-1])
                continue
            return "{}"
        except Exception as e:
            if m != models_to_try[-1]:
                logger.warning("VertexAI: Error checking grammar with model %s: %s; trying fallback %s", m, e, models_to_try[-1])
                continue
            logger.error(f"VertexAI: Error checking grammar: {e}", exc_info=True)
            return "{}"
    return "{}"


def _normalize_ref_key_part(value: object) -> str:
    if value is None:
        return ""
    s = str(value).strip()
    if not s:
        return ""
    return " ".join(s.split()).lower()


_MAX_CROSS_REF_ITEMS_PER_ARRAY = 500


def _cross_ref_item_dedupe_key(item: dict, idx: int) -> str:
    """
    Stable identity for one logical issue; ignores variable issue/clauseLocation wording
    when clause + referenceText are present.

    Safeguards:
    - If clause and referenceText are both empty, fall back to clauseLocation + issue + target
      so unrelated malformed rows are not merged into one.
    - If all identity fields are empty, use index so rows never incorrectly collapse together.
    """
    c = _normalize_ref_key_part(item.get("clause"))
    r = _normalize_ref_key_part(item.get("referenceText"))
    t = _normalize_ref_key_part(item.get("targetClauseLabel") or "")
    if c or r:
        return f"{c}\x01{r}\x01{t}"
    loc = _normalize_ref_key_part(item.get("clauseLocation"))
    iss = _normalize_ref_key_part(item.get("issue"))
    if not loc and not iss and not t:
        return f"no_identity\x01{idx}"
    return f"weak\x01{loc}\x01{iss}\x01{t}"


def _dedupe_cross_reference_array(items: list) -> list:
    seen: set[str] = set()
    out: list = []
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        k = _cross_ref_item_dedupe_key(item, idx)
        if k in seen:
            continue
        seen.add(k)
        out.append(item)
    if len(out) > _MAX_CROSS_REF_ITEMS_PER_ARRAY:
        logger.warning(
            "Cross-reference array truncated from %d to %d items (safeguard cap)",
            len(out),
            _MAX_CROSS_REF_ITEMS_PER_ARRAY,
        )
        out = out[:_MAX_CROSS_REF_ITEMS_PER_ARRAY]
    return out


def _dedupe_cross_reference_payload(parsed: dict) -> dict:
    """Drop duplicate rows that differ only in issue text or clauseLocation snippets."""
    if not isinstance(parsed, dict):
        return parsed
    try:
        out = dict(parsed)
        for key in ("mistakenCrossReferences", "nonExistentClauseReferences", "manualTextCrossReferences"):
            if key in out and isinstance(out[key], list):
                out[key] = _dedupe_cross_reference_array(out[key])
        if "misreferences" in out and isinstance(out["misreferences"], list):
            out["misreferences"] = _dedupe_cross_reference_array(out["misreferences"])
        return out
    except Exception as e:
        logger.warning("Cross-reference dedupe failed; returning un-deduped payload: %s", e, exc_info=True)
        return parsed


def check_references_vertexai(document_text, model=None):
    """
    Check cross-references in a document using Vertex AI (Gemini 3.1 Pro preview; fallback to 2.5 Pro).
    
    Args:
        document_text: The full text of the legal document
        model: Model to use (default: gemini-2.5-pro)
    
    Returns:
        JSON string containing reference analysis
    """
    if model is None:
        model = SUPER_MODEL
    logger.info(f"VertexAI: Checking references with {model}. Doc length: {len(document_text)}")
    
    # Get the system instruction
    system_instruction = system_prompts.get_reference_check_prompt()
    
    # Format the user prompt into the message structure
    messages = [{"role": "user", "parts": [{"text": document_text}]}]
    
    def _sanitize_json_text(text: str) -> str:
        if not text:
            return text
        return re.sub(r"[\x00-\x08\x0B\x0C\x0E-\x1F]", "", text)

    def _validate_ref_item(item: dict) -> bool:
        if not isinstance(item, dict):
            return False
        for k in ["clause", "referenceText", "issue", "clauseLocation"]:
            if k not in item:
                return False
        optional_string_fields = ["targetClauseLabel", "targetSnippet", "suggestedReferenceText", "fixRationale"]
        for field_name in optional_string_fields:
            if field_name in item and item[field_name] is not None and not isinstance(item[field_name], str):
                return False
        if "suggestedTargetClauseLabels" in item:
            labels = item["suggestedTargetClauseLabels"]
            if not isinstance(labels, list):
                return False
            if any((label is not None and not isinstance(label, str)) for label in labels):
                return False
        if "relatedClauses" in item:
            if not isinstance(item["relatedClauses"], list):
                return False
            for related in item["relatedClauses"]:
                if not isinstance(related, dict):
                    return False
                if "text" not in related or "location" not in related:
                    return False
        return True

    def _validate_reference_schema(obj) -> bool:
        if not isinstance(obj, dict):
            return False
        # New format: three arrays
        for key in ["mistakenCrossReferences", "nonExistentClauseReferences", "manualTextCrossReferences"]:
            if key not in obj or not isinstance(obj[key], list):
                return False
            for item in obj[key]:
                if not _validate_ref_item(item):
                    return False
        return True

    def _normalize_reference_result(raw_text: str):
        if not raw_text:
            return None
        cleaned = _sanitize_json_text(raw_text.strip())
        try:
            parsed = json.loads(cleaned)
            if _validate_reference_schema(parsed):
                return parsed
            # Backward compatibility: old format with single "misreferences" array
            if isinstance(parsed, dict) and "misreferences" in parsed and isinstance(parsed["misreferences"], list):
                all_valid = all(_validate_ref_item(item) for item in parsed["misreferences"])
                if all_valid:
                    return {
                        "mistakenCrossReferences": [],
                        "nonExistentClauseReferences": parsed["misreferences"],
                        "manualTextCrossReferences": [],
                    }
            return None
        except Exception:
            match = re.search(r"\{[\s\S]*\}", cleaned)
            if match:
                try:
                    parsed = json.loads(_sanitize_json_text(match.group(0)))
                    if _validate_reference_schema(parsed):
                        return parsed
                    if isinstance(parsed, dict) and "misreferences" in parsed and isinstance(parsed["misreferences"], list):
                        if all(_validate_ref_item(item) for item in parsed["misreferences"]):
                            return {
                                "mistakenCrossReferences": [],
                                "nonExistentClauseReferences": parsed["misreferences"],
                                "manualTextCrossReferences": [],
                            }
                except Exception:
                    pass
        return None

    def _repair_reference_json(raw_text: str, repair_model: str):
        if not raw_text:
            return None
        repair_system_prompt = (
            "You are a JSON repair assistant. Your job is to fix and return a single valid JSON object "
            "with exactly these three arrays: mistakenCrossReferences, nonExistentClauseReferences, manualTextCrossReferences. "
            "Each array contains objects with: clause (string), referenceText (string), issue (string), clauseLocation (string); "
            "optional: targetClauseLabel (string, for manualTextCrossReferences), targetSnippet (string), "
            "suggestedReferenceText (string, recommended for mistakenCrossReferences and nonExistentClauseReferences), "
            "suggestedTargetClauseLabels (array of strings), fixRationale (string), relatedClauses (array of { text, location }). "
            "Output ONLY valid JSON. No markdown or extra text."
        )
        try:
            response = client.models.generate_content(
                model=repair_model,
                contents=[{"role": "user", "parts": [{"text": _sanitize_json_text(raw_text)}]}],
                config=GenerateContentConfig(
                    system_instruction=repair_system_prompt,
                    temperature=0.0,
                    candidate_count=1,
                    max_output_tokens=50000,  # Match main function token limit
                    safety_settings=safety_settings,
                    response_mime_type="application/json",
                    thinking_config=ThinkingConfig(),
                ),
            )
            if not response or not response.text:
                return None
            return _normalize_reference_result(response.text)
        except Exception as e:
            logger.warning(f"VertexAI: JSON repair attempt failed: {e}")
            return None

    def _is_deadline_exceeded_error(exc: Exception) -> bool:
        text = str(exc or "").lower()
        return "deadline_exceeded" in text or "deadline expired" in text or "504" in text

    models_to_try = _build_models_to_try(model)
    for m in models_to_try:
        for attempt in range(2):
            try:
                response = _client_for_model_attempt(models_to_try, m).models.generate_content(
                    model=m,
                    contents=messages,
                    config=GenerateContentConfig(
                        system_instruction=system_instruction,
                        temperature=0.1,
                        candidate_count=1,
                        max_output_tokens=50000,
                        safety_settings=safety_settings,
                        response_mime_type="application/json",
                        thinking_config=ThinkingConfig(),
                    ),
                )
                if not response or not response.text:
                    raise RuntimeError(f"Empty response from references model {m}")
                raw_text = _sanitize_json_text(response.text.strip())
                parsed = _normalize_reference_result(raw_text)
                if not parsed:
                    parsed = _repair_reference_json(raw_text, m)
                if parsed:
                    parsed = _dedupe_cross_reference_payload(parsed)
                    return json.dumps(parsed)
                raise RuntimeError(f"Unparseable references response from model {m}")
            except Exception as e:
                is_last_attempt = attempt == 1
                if _is_deadline_exceeded_error(e) and not is_last_attempt:
                    logger.warning("VertexAI: Deadline exceeded for references (model %s). Retrying once.", m)
                    continue
                if m != models_to_try[-1]:
                    logger.warning("VertexAI: Error checking references with model %s: %s; trying fallback %s", m, e, models_to_try[-1])
                    continue
                logger.error(f"VertexAI: Error checking references: {e}", exc_info=True)
                raise RuntimeError(f"Reference check failed for model {m}: {e}") from e
    raise RuntimeError("Reference check failed: no model attempts succeeded")


def check_legal_vertexai(document_text, model=None):
    """
    Check legislation/statutes/points of law using Vertex AI with Google Search.
    Uses Gemini 3.1 Pro (preview); falls back to Gemini 2.5 Pro if unreachable.

    Args:
        document_text: The full text of the legal document
        model: Model to use (default: gemini-2.5-pro)

    Returns:
        JSON string containing wrongReferencing and wrongLawCited arrays
    """
    if model is None:
        model = SUPER_MODEL
    logger.info(f"VertexAI: Checking legal (legislation/statutes) with {model}, Google Search enabled. Doc length: {len(document_text)}")

    system_instruction = system_prompts.get_legal_check_prompt()
    messages = [{"role": "user", "parts": [{"text": document_text}]}]

    # Legal check uses Google Search to verify citations and statutes
    tools = [enterprise_web_search_tool]

    def _sanitize_json_text(text: str) -> str:
        if not text:
            return text
        return re.sub(r"[\x00-\x08\x0B\x0C\x0E-\x1F]", "", text)

    def _validate_legal_item(item: dict, keys: list) -> bool:
        if not isinstance(item, dict):
            return False
        for k in keys:
            if k not in item:
                return False
        return True

    def _validate_legal_schema(obj) -> bool:
        if not isinstance(obj, dict):
            return False
        for key in ["wrongReferencing", "wrongLawCited"]:
            if key not in obj or not isinstance(obj[key], list):
                return False
            ref_keys = ["citation", "issue", "documentLocation"]
            law_keys = ["citedText", "issue", "documentLocation"]
            for item in obj["wrongReferencing"]:
                if not _validate_legal_item(item, ref_keys):
                    return False
            for item in obj["wrongLawCited"]:
                if not _validate_legal_item(item, law_keys):
                    return False
        return True

    def _normalize_legal_result(raw_text: str):
        if not raw_text:
            return None
        cleaned = _sanitize_json_text(raw_text.strip())
        try:
            parsed = json.loads(cleaned)
            return parsed if _validate_legal_schema(parsed) else None
        except Exception:
            match = re.search(r"\{[\s\S]*\}", cleaned)
            if match:
                try:
                    parsed = json.loads(_sanitize_json_text(match.group(0)))
                    return parsed if _validate_legal_schema(parsed) else None
                except Exception:
                    pass
        return None

    def _repair_legal_json(raw_text: str, repair_model: str):
        if not raw_text:
            return None
        repair_system_prompt = (
            "You are a JSON repair assistant. Return a single valid JSON object with exactly: "
            "wrongReferencing: array of { citation, issue, documentLocation }; "
            "wrongLawCited: array of { citedText, issue, documentLocation, correctCitation (optional) }. "
            "Output ONLY valid JSON. No markdown or extra text."
        )
        try:
            response = client.models.generate_content(
                model=repair_model,
                contents=[{"role": "user", "parts": [{"text": _sanitize_json_text(raw_text)}]}],
                config=GenerateContentConfig(
                    system_instruction=repair_system_prompt,
                    temperature=0.0,
                    candidate_count=1,
                    max_output_tokens=50000,
                    safety_settings=safety_settings,
                    response_mime_type="application/json",
                    thinking_config=ThinkingConfig(),
                ),
            )
            if not response or not response.text:
                return None
            return _normalize_legal_result(response.text)
        except Exception as e:
            logger.warning(f"VertexAI: Legal check JSON repair failed: {e}")
            return None

    models_to_try = _build_models_to_try(model)
    for m in models_to_try:
        try:
            response = _client_for_model_attempt(models_to_try, m).models.generate_content(
                model=m,
                contents=messages,
                config=GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0.1,
                    candidate_count=1,
                    max_output_tokens=50000,
                    safety_settings=safety_settings,
                    thinking_config=ThinkingConfig(),
                    tools=tools,
                ),
            )
            log_grounding_metadata(response)
            if not response or not response.text:
                if m != models_to_try[-1]:
                    logger.warning("VertexAI: Empty response for legal (model %s), trying fallback %s", m, models_to_try[-1])
                    continue
                return "{}"
            raw_text = _sanitize_json_text(response.text.strip())
            parsed = _normalize_legal_result(raw_text)
            if not parsed:
                parsed = _repair_legal_json(raw_text, m)
            if parsed:
                return json.dumps(parsed)
            if m != models_to_try[-1]:
                logger.warning("VertexAI: Failed to parse JSON from legal model %s, trying fallback %s", m, models_to_try[-1])
                continue
            # Last model failed - return empty structure
            parsed = {"wrongReferencing": [], "wrongLawCited": []}
            return json.dumps(parsed)
        except Exception as e:
            if m != models_to_try[-1]:
                logger.warning("VertexAI: Error checking legal with model %s: %s; trying fallback %s", m, e, models_to_try[-1])
                continue
            logger.error(f"VertexAI: Error checking legal: {e}", exc_info=True)
            raise
    return "{}"


def check_citations_vertexai(footnotes_text, model=None):
    """
    Scan footnotes for SAL citation conformance using Vertex AI with Google Search.

    Args:
        footnotes_text: Formatted footnote text (e.g. "[Footnote 1]: ...")
        model: Model to use (default: SUPER_MODEL)

    Returns:
        JSON string containing citations array with issues and corrections
    """
    if model is None:
        model = SUPER_MODEL
    logger.info(f"VertexAI: Checking citations with {model}, Google Search enabled. Text length: {len(footnotes_text)}")

    system_instruction = system_prompts.get_citation_scan_prompt()
    messages = [{"role": "user", "parts": [{"text": footnotes_text}]}]
    tools = [enterprise_web_search_tool]

    def _validate_citation_scan_schema(obj) -> bool:
        if not isinstance(obj, dict):
            return False
        if "citations" not in obj or not isinstance(obj["citations"], list):
            return False
        for item in obj["citations"]:
            if not isinstance(item, dict):
                return False
            for k in ["footnoteNumber", "originalText", "classifiedType", "correctedText", "isCorrect"]:
                if k not in item:
                    return False
        return True

    def _normalize_citation_scan_result(raw_text: str):
        if not raw_text:
            return None
        cleaned = re.sub(r"[\x00-\x08\x0B\x0C\x0E-\x1F]", "", raw_text.strip())
        try:
            parsed = json.loads(cleaned)
            return parsed if _validate_citation_scan_schema(parsed) else None
        except Exception:
            match = re.search(r"\{[\s\S]*\}", cleaned)
            if match:
                try:
                    parsed = json.loads(re.sub(r"[\x00-\x08\x0B\x0C\x0E-\x1F]", "", match.group(0)))
                    return parsed if _validate_citation_scan_schema(parsed) else None
                except Exception:
                    pass
        return None

    def _repair_citation_scan_json(raw_text: str, repair_model: str):
        if not raw_text:
            return None
        repair_prompt = (
            "You are a JSON repair assistant. Return a single valid JSON object with: "
            "citations: array of { footnoteNumber (int), originalText (str), classifiedType (str), "
            "issues (array of { rule, description, field }), correctedText (str), isCorrect (bool) }. "
            "Output ONLY valid JSON."
        )
        try:
            response = client.models.generate_content(
                model=repair_model,
                contents=[{"role": "user", "parts": [{"text": re.sub(r'[\x00-\x08\x0B\x0C\x0E-\x1F]', '', raw_text)}]}],
                config=GenerateContentConfig(
                    system_instruction=repair_prompt,
                    temperature=0.0,
                    candidate_count=1,
                    max_output_tokens=50000,
                    safety_settings=safety_settings,
                    response_mime_type="application/json",
                    thinking_config=ThinkingConfig(),
                ),
            )
            if not response or not response.text:
                return None
            return _normalize_citation_scan_result(response.text)
        except Exception as e:
            logger.warning(f"VertexAI: Citation scan JSON repair failed: {e}")
            return None

    models_to_try = _build_models_to_try(model)
    for m in models_to_try:
        try:
            response = _client_for_model_attempt(models_to_try, m).models.generate_content(
                model=m,
                contents=messages,
                config=GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0.1,
                    candidate_count=1,
                    max_output_tokens=50000,
                    safety_settings=safety_settings,
                    thinking_config=ThinkingConfig(),
                    tools=tools,
                ),
            )
            log_grounding_metadata(response)
            if not response or not response.text:
                if m != models_to_try[-1]:
                    logger.warning("VertexAI: Empty response for citation scan (model %s), trying fallback %s", m, models_to_try[-1])
                    continue
                return json.dumps({"citations": []})
            raw_text = re.sub(r"[\x00-\x08\x0B\x0C\x0E-\x1F]", "", response.text.strip())
            parsed = _normalize_citation_scan_result(raw_text)
            if not parsed:
                parsed = _repair_citation_scan_json(raw_text, m)
            if parsed:
                return json.dumps(parsed)
            if m != models_to_try[-1]:
                logger.warning("VertexAI: Failed to parse JSON from citation scan model %s, trying fallback %s", m, models_to_try[-1])
                continue
            return json.dumps({"citations": []})
        except Exception as e:
            if m != models_to_try[-1]:
                logger.warning("VertexAI: Error scanning citations with model %s: %s; trying fallback %s", m, e, models_to_try[-1])
                continue
            logger.error(f"VertexAI: Error scanning citations: {e}", exc_info=True)
            return json.dumps({"citations": []})
    return json.dumps({"citations": []})


def format_citation_vertexai(raw_text, override_type=None, model=None):
    """
    Auto-classify and format a single citation from raw text using Vertex AI with Google Search.

    Args:
        raw_text: The raw/informal citation text from the user
        override_type: Optional user override of AI classification
        model: Model to use (default: CITATION_MODEL = gemini-2.5-flash; fallback gemini-2.5-pro)

    Returns:
        JSON string containing classifiedType, extractedFields, formattedCitation, confidence, notes
    """
    if model is None:
        model = CITATION_MODEL
    logger.info(f"VertexAI: Formatting citation with {model}, Google Search enabled. Text length: {len(raw_text)}")

    system_instruction = system_prompts.get_citation_format_prompt()
    user_text = raw_text
    if override_type:
        user_text = f"[User override: classify this as type '{override_type}']\n\n{raw_text}"
    messages = [{"role": "user", "parts": [{"text": user_text}]}]
    has_url = bool(re.search(r"https?://", raw_text))
    tools = [enterprise_web_search_tool, url_context_tool] if has_url else [enterprise_web_search_tool]

    def _validate_citation_format_schema(obj) -> bool:
        if not isinstance(obj, dict):
            return False
        for k in ["classifiedType", "formattedCitation"]:
            if k not in obj:
                return False
        return True

    def _normalize_citation_format_result(raw_text: str):
        if not raw_text:
            return None
        cleaned = re.sub(r"[\x00-\x08\x0B\x0C\x0E-\x1F]", "", raw_text.strip())
        try:
            parsed = json.loads(cleaned)
            return parsed if _validate_citation_format_schema(parsed) else None
        except Exception:
            match = re.search(r"\{[\s\S]*\}", cleaned)
            if match:
                try:
                    parsed = json.loads(re.sub(r"[\x00-\x08\x0B\x0C\x0E-\x1F]", "", match.group(0)))
                    return parsed if _validate_citation_format_schema(parsed) else None
                except Exception:
                    pass
        return None

    models_to_try = _build_models_to_try(model)
    for m in models_to_try:
        try:
            gen_config = GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.1,
                candidate_count=1,
                max_output_tokens=8192,
                safety_settings=safety_settings,
                thinking_config=ThinkingConfig(),
                tools=tools,
            )
            response = _client_for_model_attempt(models_to_try, m).models.generate_content(
                model=m,
                contents=messages,
                config=gen_config,
            )
            log_grounding_metadata(response)
            if not response or not response.text:
                if m != models_to_try[-1]:
                    logger.warning("VertexAI: Empty response for citation format (model %s), trying fallback %s", m, models_to_try[-1])
                    continue
                return json.dumps({"classifiedType": "unknown", "formattedCitation": raw_text, "confidence": 0, "notes": ["AI returned empty response"], "extractedFields": {}})
            result_text = re.sub(r"[\x00-\x08\x0B\x0C\x0E-\x1F]", "", response.text.strip())
            parsed = _normalize_citation_format_result(result_text)
            if parsed:
                if "confidence" not in parsed:
                    parsed["confidence"] = 0.8
                if "notes" not in parsed:
                    parsed["notes"] = []
                if "extractedFields" not in parsed:
                    parsed["extractedFields"] = {}
                # Normalize AI-provided sources (from prompt: 1–3 URLs for verification)
                if "sources" in parsed and isinstance(parsed["sources"], list):
                    parsed["sources"] = [
                        {"url": str(s.get("url", "")).strip(), "title": (s.get("title") or "").strip() or None}
                        for s in parsed["sources"][:5] if isinstance(s, dict) and s.get("url")
                    ]
                else:
                    parsed["sources"] = []
                # Normalize variants (citation + label + url per variant)
                if "variants" in parsed and isinstance(parsed["variants"], list):
                    parsed["variants"] = [
                        {"citation": str(v.get("citation", "")).strip(), "label": (v.get("label") or "").strip() or None, "url": str(v.get("url", "")).strip()}
                        for v in parsed["variants"][:8] if isinstance(v, dict) and v.get("citation") and v.get("url")
                    ]
                else:
                    parsed["variants"] = []
                # Extract grounding sources when API provides them (often empty with Enterprise Search)
                try:
                    cand = response.candidates[0] if response.candidates else None
                    if cand:
                        parsed["groundingSources"] = _extract_grounding_sources_from_candidate(cand, max_sources=5)
                except Exception as e:
                    logger.debug(f"Could not attach grounding sources to citation result: {e}")
                return json.dumps(parsed)
            if m != models_to_try[-1]:
                logger.warning("VertexAI: Failed to parse JSON from citation format model %s, trying fallback %s", m, models_to_try[-1])
                continue
            return json.dumps({"classifiedType": "unknown", "formattedCitation": raw_text, "confidence": 0, "notes": ["Could not parse AI response"], "extractedFields": {}})
        except Exception as e:
            if m != models_to_try[-1]:
                logger.warning("VertexAI: Error formatting citation with model %s: %s; trying fallback %s", m, e, models_to_try[-1])
                continue
            logger.error(f"VertexAI: Error formatting citation: {e}", exc_info=True)
            return json.dumps({"classifiedType": "unknown", "formattedCitation": raw_text, "confidence": 0, "notes": [str(e)], "extractedFields": {}})
    return json.dumps({"classifiedType": "unknown", "formattedCitation": raw_text, "confidence": 0, "notes": ["All models failed"], "extractedFields": {}})


def detect_sections_vertexai(document_text, paragraphs, model=None):
    """
    Detect document sections using Vertex AI when headings are not available (Gemini 3.1 Pro preview; fallback to 2.5 Pro).
    
    Args:
        document_text: The full text of the legal document
        paragraphs: List of paragraph texts with their indices
        model: Model to use (default: gemini-2.5-pro)
    
    Returns:
        JSON string containing section information
    """
    if model is None:
        model = SUPER_MODEL
    logger.info(f"VertexAI: Detecting sections with {model}. Doc length: {len(document_text)}")
    
    # Get the system instruction
    system_instruction = system_prompts.get_section_detection_prompt()
    
    # Format paragraphs with indices for the AI
    paragraphs_with_indices = "\n".join([f"[{i}] {para}" for i, para in enumerate(paragraphs[:200])])  # Limit to first 200 paragraphs
    
    user_prompt = f"""Analyse the following document and identify logical sections.

Document text:
{document_text[:50000]}  # Limit to 50k chars

Paragraphs with indices:
{paragraphs_with_indices}

Identify sections based on content structure and topic changes. Return sections with paragraph indices."""
    
    # Format the user prompt into the message structure
    messages = [{"role": "user", "parts": [{"text": user_prompt}]}]
    
    def _sanitize_json_text(text: str) -> str:
        if not text:
            return text
        return re.sub(r"[\x00-\x08\x0B\x0C\x0E-\x1F]", "", text)

    def _validate_sections_schema(obj) -> bool:
        if not isinstance(obj, dict):
            return False
        if "sections" not in obj or not isinstance(obj["sections"], list):
            return False
        for section in obj["sections"]:
            if not isinstance(section, dict):
                return False
            for k in ["id", "name", "startParagraph", "endParagraph"]:
                if k not in section:
                    return False
        return True

    def _normalize_sections_result(raw_text: str):
        if not raw_text:
            return None
        cleaned = _sanitize_json_text(raw_text.strip())
        try:
            parsed = json.loads(cleaned)
            return parsed if _validate_sections_schema(parsed) else None
        except Exception:
            match = re.search(r"\{[\s\S]*\}", cleaned)
            if match:
                try:
                    parsed = json.loads(_sanitize_json_text(match.group(0)))
                    return parsed if _validate_sections_schema(parsed) else None
                except Exception:
                    return None
        return None

    models_to_try = _build_models_to_try(model)
    for m in models_to_try:
        try:
            response = _client_for_model_attempt(models_to_try, m).models.generate_content(
                model=m,
                contents=messages,
                config=GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0.1,
                    candidate_count=1,
                    max_output_tokens=10000,
                    safety_settings=safety_settings,
                    response_mime_type="application/json",
                    thinking_config=ThinkingConfig(),
                ),
            )
            if not response or not response.text:
                if m != models_to_try[-1]:
                    logger.warning("VertexAI: Empty response for section detection (model %s), trying fallback %s", m, models_to_try[-1])
                    continue
                return "{}"
            raw_text = _sanitize_json_text(response.text.strip())
            parsed = _normalize_sections_result(raw_text)
            if parsed:
                return json.dumps(parsed)
            if m != models_to_try[-1]:
                logger.warning("VertexAI: Failed to parse JSON from section detection model %s, trying fallback %s", m, models_to_try[-1])
                continue
            # Last model failed - return empty structure
            parsed = {"sections": []}
            return json.dumps(parsed)
        except Exception as e:
            if m != models_to_try[-1]:
                logger.warning("VertexAI: Error detecting sections with model %s: %s; trying fallback %s", m, e, models_to_try[-1])
                continue
            logger.error(f"VertexAI: Error detecting sections: {e}", exc_info=True)
            return "{}"
    return "{}"

def detect_headings_vertexai(document_text, paragraphs, model=None):
    """
    Detect headings in a document using Vertex AI when no heading styles are applied.
    
    Args:
        document_text: The full text of the document
        paragraphs: List of paragraph texts
        model: Model to use (default from model_config; falls back per MODEL_FALLBACK)
    
    Returns:
        JSON string containing detected headings
    """
    if model is None:
        model = DEFAULT_FALLBACK
    logger.info(f"VertexAI: Detecting headings with {model}. Doc length: {len(document_text)}")
    
    system_instruction = system_prompts.get_heading_detection_prompt()
    
    paragraphs_with_indices = "\n".join([f"[{i}] {para}" for i, para in enumerate(paragraphs[:300])])
    
    user_prompt = f"""Analyse the following document and identify which paragraphs serve as headings or section titles.

Paragraphs with indices:
{paragraphs_with_indices}

Identify headings based on numbering patterns, capitalization, brevity, and structural role. Return them with paragraph indices and heading levels."""
    
    messages = [{"role": "user", "parts": [{"text": user_prompt}]}]
    
    def _sanitize_json_text(text: str) -> str:
        if not text:
            return text
        return re.sub(r"[\x00-\x08\x0B\x0C\x0E-\x1F]", "", text)

    def _validate_headings_schema(obj) -> bool:
        if not isinstance(obj, dict):
            return False
        if "headings" not in obj or not isinstance(obj["headings"], list):
            return False
        for h in obj["headings"]:
            if not isinstance(h, dict):
                return False
            for k in ["text", "level", "paragraphIndex"]:
                if k not in h:
                    return False
        return True

    def _normalize_headings_result(raw_text: str):
        if not raw_text:
            return None
        cleaned = _sanitize_json_text(raw_text.strip())
        try:
            parsed = json.loads(cleaned)
            return parsed if _validate_headings_schema(parsed) else None
        except Exception:
            match = re.search(r"\{[\s\S]*\}", cleaned)
            if match:
                try:
                    parsed = json.loads(_sanitize_json_text(match.group(0)))
                    return parsed if _validate_headings_schema(parsed) else None
                except Exception:
                    return None
        return None

    models_to_try = _build_models_to_try(model)
    for m in models_to_try:
        try:
            response = _client_for_model_attempt(models_to_try, m).models.generate_content(
                model=m,
                contents=messages,
                config=GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0.1,
                    candidate_count=1,
                    max_output_tokens=10000,
                    safety_settings=safety_settings,
                    response_mime_type="application/json",
                    thinking_config=ThinkingConfig(),
                ),
            )
            if not response or not response.text:
                if m != models_to_try[-1]:
                    logger.warning("VertexAI: Empty response for heading detection (model %s), trying fallback %s", m, models_to_try[-1])
                    continue
                return '{"headings": []}'
            raw_text = _sanitize_json_text(response.text.strip())
            parsed = _normalize_headings_result(raw_text)
            if parsed:
                return json.dumps(parsed)
            if m != models_to_try[-1]:
                logger.warning("VertexAI: Failed to parse JSON from heading detection model %s, trying fallback %s", m, models_to_try[-1])
                continue
            return '{"headings": []}'
        except Exception as e:
            if m != models_to_try[-1]:
                logger.warning("VertexAI: Error detecting headings with model %s: %s; trying fallback %s", m, e, models_to_try[-1])
                continue
            logger.error(f"VertexAI: Error detecting headings: {e}", exc_info=True)
            return '{"headings": []}'
    return '{"headings": []}'


def categorize_uncategorized_usages_vertexai(term, usages, document_text, model=None):
    """
    Categorize term usages that couldn't be matched to sections using AI (Gemini 3.1 Pro preview; fallback to 2.5 Pro).
    
    Args:
        term: The term being categorized
        usages: List of usage objects with sentence, paragraphText, searchContext
        document_text: The full text of the document for context
        model: Model to use (default: gemini-2.5-pro)
    
    Returns:
        JSON string containing categorized usages
    """
    if model is None:
        model = SUPER_MODEL
    logger.info(f"VertexAI: Categorizing uncategorized usages for term '{term}'. Usage count: {len(usages)}")
    
    # Get the system instruction
    system_instruction = system_prompts.get_section_categorization_prompt()
    
    # Format usages for the AI
    usages_text = "\n".join([
        f"Usage {i+1}:\n  Sentence: {u.get('sentence', '')}\n  Context: {u.get('paragraphText', '')[:200]}"
        for i, u in enumerate(usages[:50])  # Limit to 50 usages
    ])
    
    user_prompt = f"""Analyse the following term usages that couldn't be matched to identified document sections and categorize them into logical groups.

Term: {term}

Uncategorized Usages:
{usages_text}

Document Context (first 10000 chars):
{document_text[:10000]}

Group these usages into logical categories based on their content and context."""
    
    # Format the user prompt into the message structure
    messages = [{"role": "user", "parts": [{"text": user_prompt}]}]
    
    def _sanitize_json_text(text: str) -> str:
        if not text:
            return text
        return re.sub(r"[\x00-\x08\x0B\x0C\x0E-\x1F]", "", text)

    def _validate_categorization_schema(obj) -> bool:
        if not isinstance(obj, dict):
            return False
        if "categories" not in obj or not isinstance(obj["categories"], list):
            return False
        for category in obj["categories"]:
            if not isinstance(category, dict):
                return False
            for k in ["id", "name", "usages"]:
                if k not in category:
                    return False
            if not isinstance(category["usages"], list):
                return False
        return True

    def _normalize_categorization_result(raw_text: str):
        if not raw_text:
            return None
        cleaned = _sanitize_json_text(raw_text.strip())
        try:
            parsed = json.loads(cleaned)
            return parsed if _validate_categorization_schema(parsed) else None
        except Exception:
            match = re.search(r"\{[\s\S]*\}", cleaned)
            if match:
                try:
                    parsed = json.loads(_sanitize_json_text(match.group(0)))
                    return parsed if _validate_categorization_schema(parsed) else None
                except Exception:
                    return None
        return None

    models_to_try = _build_models_to_try(model)
    for m in models_to_try:
        try:
            response = _client_for_model_attempt(models_to_try, m).models.generate_content(
                model=m,
                contents=messages,
                config=GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0.1,
                    candidate_count=1,
                    max_output_tokens=20000,
                    safety_settings=safety_settings,
                    response_mime_type="application/json",
                    thinking_config=ThinkingConfig(),
                ),
            )
            if not response or not response.text:
                if m != models_to_try[-1]:
                    logger.warning("VertexAI: Empty response for categorization (model %s), trying fallback %s", m, models_to_try[-1])
                    continue
                return "{}"
            raw_text = _sanitize_json_text(response.text.strip())
            parsed = _normalize_categorization_result(raw_text)
            if parsed:
                return json.dumps(parsed)
            if m != models_to_try[-1]:
                logger.warning("VertexAI: Failed to parse JSON from categorization model %s, trying fallback %s", m, models_to_try[-1])
                continue
            # Last model failed - return empty structure
            parsed = {"categories": []}
            return json.dumps(parsed)
        except Exception as e:
            if m != models_to_try[-1]:
                logger.warning("VertexAI: Error categorizing usages with model %s: %s; trying fallback %s", m, e, models_to_try[-1])
                continue
            logger.error(f"VertexAI: Error categorizing usages: {e}", exc_info=True)
            return "{}"
    return "{}"