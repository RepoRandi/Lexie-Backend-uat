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
from system_prompts import SystemPrompts
from gemini_hyperparameters import hyperparameters
from shared.config.env_config import GOOGLE_CLOUD_PROJECT, GOOGLE_CLOUD_LOCATION, GOOGLE_GENAI_USE_VERTEXAI
from shared.memory.instructions import MEMORY_INSTRUCTION

PROJECT_ID = GOOGLE_CLOUD_PROJECT
LOCATION = GOOGLE_CLOUD_LOCATION
USE_VERTEXAI = GOOGLE_GENAI_USE_VERTEXAI

PLACEHOLDER_THOUGHT_HEADER = "Determining next steps"
PLACEHOLDER_THOUGHT_HEADER_CN = "确定下一步"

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

# Timeout for primary model so we fail fast and retry with fallback (one short attempt)
PRIMARY_MODEL_TIMEOUT_SECONDS = 10
PRIMARY_MODEL_TIMEOUT_MS = PRIMARY_MODEL_TIMEOUT_SECONDS * 1000

# Initialize the client (default timeout for fallback and single-model calls)
client = genai.Client(
    project=PROJECT_ID,
    location=LOCATION,
    vertexai=USE_VERTEXAI,
    http_options=HttpOptions(api_version="v1"),
    # http_options=HttpOptions(api_version="v1beta1"), # when URL context is no longer experimental
)

# Client with short timeout for first attempt at primary model only (faster fallback on 429/slow)
client_primary_timeout = genai.Client(
    project=PROJECT_ID,
    location=LOCATION,
    vertexai=USE_VERTEXAI,
    http_options=HttpOptions(api_version="v1", timeout=PRIMARY_MODEL_TIMEOUT_MS),
)

# Initialize system prompts manager
system_prompts = SystemPrompts()

# Fallback to Gemini 2.5 when Gemini 3 flash preview is unreachable (pro path uses 2.5-pro only)
MODEL_FALLBACK = {
    "gemini-2.5-flash": "gemini-2.5-flash",
}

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

# Enterprise Web Search tool
enterprise_web_search_tool = Tool(enterprise_web_search=EnterpriseWebSearch())
# enterprise_web_search_tool = Tool(google_search=GoogleSearch())

# URL Context tool
url_context_tool = Tool(url_context=UrlContext())


def _client_for_model_attempt(models_to_try, current_model):
    """Use short-timeout client for first attempt only, so we fall back quickly on 429/slow."""
    if len(models_to_try) > 1 and current_model is models_to_try[0]:
        return client_primary_timeout
    return client


def _safe_getattr(obj, name, default=None):
    try:
        return getattr(obj, name)
    except Exception:
        return default

def log_grounding_metadata(response) -> None:
    """Print grounding metadata (queries, chunks, supports) if present."""
    try:
        if not response or not _safe_getattr(response, 'candidates'):
            return
        candidate = response.candidates[0]
        gm = _safe_getattr(candidate, 'grounding_metadata')
        if not gm:
            logger.info("No grounding metadata present on response.")
            return

        # Web search queries
        queries = _safe_getattr(gm, 'web_search_queries') or _safe_getattr(gm, 'webSearchQueries') or []
        if queries:
            logger.info("Grounding: web_search_queries:")
            for q in queries:
                logger.info(f"  - {q}")

        # Search entry point
        sep = _safe_getattr(gm, 'search_entry_point') or _safe_getattr(gm, 'searchEntryPoint')
        if sep:
            rendered = _safe_getattr(sep, 'rendered_content') or _safe_getattr(sep, 'renderedContent')
            if rendered:
                logger.info("Grounding: search_entry_point.rendered_content present (HTML omitted)")

        # Chunks
        chunks = _safe_getattr(gm, 'grounding_chunks') or _safe_getattr(gm, 'groundingChunks') or []
        if chunks:
            logger.info("Grounding: grounding_chunks:")
            for idx, ch in enumerate(chunks):
                web = _safe_getattr(ch, 'web')
                uri = _safe_getattr(web, 'uri') if web else None
                title = _safe_getattr(web, 'title') if web else None
                logger.info(f"  [{idx + 1}] title={title!r} uri={uri}")

        # Supports
        supports = _safe_getattr(gm, 'grounding_supports') or _safe_getattr(gm, 'groundingSupports') or []
        if supports:
            logger.info("Grounding: grounding_supports:")
            for s in supports:
                seg = _safe_getattr(s, 'segment')
                start_index = _safe_getattr(seg, 'start_index') if seg else None
                end_index = _safe_getattr(seg, 'end_index') if seg else None
                seg_text = _safe_getattr(seg, 'text') if seg else None
                indices = _safe_getattr(s, 'grounding_chunk_indices') or _safe_getattr(s, 'groundingChunkIndices') or []
                logger.info(f"  - segment [{start_index}, {end_index}]: {seg_text!r} | chunks={list(indices)}")
    except Exception as e:
        logger.warning(f"Failed to log grounding metadata: {e}")

def add_citations(response) -> str:
    """Insert inline citations into the response text using grounding metadata.

    Format: appends [n](url) markers after supported segments, using chunk index + 1.
    Falls back to plain response.text if metadata unavailable.
    """
    try:
        base_text = _safe_getattr(response, 'text') or ''
        candidates = _safe_getattr(response, 'candidates')
        if not base_text or not candidates:
            return base_text

        gm = _safe_getattr(candidates[0], 'grounding_metadata')
        if not gm:
            return base_text

        supports: List = _safe_getattr(gm, 'grounding_supports') or _safe_getattr(gm, 'groundingSupports') or []
        chunks: List = _safe_getattr(gm, 'grounding_chunks') or _safe_getattr(gm, 'groundingChunks') or []
        if not supports or not chunks:
            return base_text

        # Sort by end_index desc to avoid index shifting when inserting
        def end_idx(s):
            seg = _safe_getattr(s, 'segment')
            return _safe_getattr(seg, 'end_index', 0) if seg else 0

        sorted_supports = sorted(supports, key=end_idx, reverse=True)

        text = base_text
        for s in sorted_supports:
            seg = _safe_getattr(s, 'segment')
            end_index = _safe_getattr(seg, 'end_index') if seg else None
            if end_index is None:
                continue
            indices = _safe_getattr(s, 'grounding_chunk_indices') or _safe_getattr(s, 'groundingChunkIndices') or []
            if not indices:
                continue

            # Basic HTML escape to avoid breaking markup
            def html_escape(value: str) -> str:
                if value is None:
                    return ''
                return (
                    str(value)
                    .replace('&', '&amp;')
                    .replace('<', '&lt;')
                    .replace('>', '&gt;')
                    .replace('"', '&quot;')
                    .replace("'", '&#39;')
                )

            links = []
            for i in indices:
                try:
                    i_int = int(i)
                except Exception:
                    continue
                if 0 <= i_int < len(chunks):
                    ch = chunks[i_int]
                    web = _safe_getattr(ch, 'web')
                    uri = _safe_getattr(web, 'uri') if web else None
                    title = _safe_getattr(web, 'title') if web else None
                    if uri:
                        esc_uri = html_escape(uri)
                        esc_title = html_escape(title) if title else html_escape(uri)
                        # Make the entire "[n] Title" clickable with tooltip and open in new tab
                        a_tag = (
                            f'<a href="{esc_uri}" title="{esc_uri}" target="_blank" '
                            f'rel="noopener noreferrer" style="color:#1a73e8; text-decoration: underline;">'
                            f'[{i_int + 1}] {esc_title}</a>'
                        )
                        links.append(a_tag)

            if links:
                citation_string = " " + ", ".join(links)
                try:
                    text = text[:end_index] + citation_string + text[end_index:]
                except Exception:
                    # If slicing fails for any reason, skip this support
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

def chat_vertexai(messages, model="gemini-2.5-flash", domain_use_case="general", user_memories=None, party_favorable_context=None):
    """
    Generate chat responses using Vertex AI with Gemini.
    
    Args:
        messages: List of message dictionaries
        model: Model to use (default: gemini-2.5-flash)
        domain_use_case: Domain for specialised prompts (default: general)
        user_memories: List of user memory strings (optional)
        party_favorable_context: Optional dict for party-favorable analysis (clarification answers)
    
    Returns:
        Generated response text
    """
    # Party-favorable mode: use dedicated system prompt built from clarification context
    if party_favorable_context and isinstance(party_favorable_context, dict):
        domain_use_case = domain_use_case or "legal"
        logger.info("Party-favorable chat mode activated")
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
    url_context_enabled = hyperparameters.get_url_context_enabled(domain_use_case, "chat")
    
    print(f"URL Context Enabled: {url_context_enabled}")
    print(f"Google Search Enabled: {google_search_enabled}")
    
    # Configure tools based on Enterprise Web Search and URL Context settings
    tools = []
    if google_search_enabled:
        tools.append(enterprise_web_search_tool)
    
    if url_context_enabled:
        tools.append(url_context_tool)
    
    # Get system instruction (party-favorable overrides domain prompt when context provided)
    if party_favorable_context and isinstance(party_favorable_context, dict):
        system_instruction = system_prompts.get_party_favorable_chat_prompt(party_favorable_context)
    else:
        system_instruction = system_prompts.get_chat_prompt(domain_use_case)
    
    # Inject memories and memory instruction
    if user_memories and len(user_memories) > 0:
        memories_text = "\n\n=== User Information (Remembered from Past Conversations) ===\n" + "\n".join([f"- {m}" for m in user_memories]) + "\n\nRemember:\n- Use this information naturally to personalize your responses\n- Reference past conversations when relevant\n- Acknowledge when you're using remembered information (e.g., \"As a patent lawyer...\" or \"Since you prefer concise answers...\")\n- Maintain continuity across conversation sessions\n- Show that you \"remember\" the user and their preferences\n=== End User Information ==="
        system_instruction += memories_text
    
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
    
    models_to_try = [model] + ([MODEL_FALLBACK[model]] if model in MODEL_FALLBACK else [])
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
            log_grounding_metadata(response)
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
            final_text = add_citations(response)
            final_text = re.sub(r'<save_memory>.*?</save_memory>', '', final_text, flags=re.DOTALL)
            return final_text
        except Exception as e:
            last_error = e
            if m != models_to_try[-1]:
                logger.warning("VertexAI: Error with model %s: %s; trying fallback %s", m, e, models_to_try[-1])
                continue
            logger.error(f"VertexAI: Error calling Gemini API: {e}", exc_info=True)
            return f"I apologize, but I encountered an error: {str(e)}. Please try again."

def edit_vertexai(prompt, model="gemini-2.5-flash", domain_use_case="general", user_memories=None, personalization_prompt=None, party_favorable_context=None):
    """
    Generate edited content using Vertex AI with Gemini.
    
    Args:
        prompt: User's editing prompt
        model: Model to use (default: gemini-2.5-flash)
        domain_use_case: Domain for specialised prompts (default: general)
        user_memories: List of user memory strings (optional)
        personalization_prompt: Pre-formatted personalization context (optional)
    
    Returns:
        Generated/edited content text
    """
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
    logger.info(f"Backend: Edit prompt received (first 200 chars): {prompt[:200]}...")
    
    # Party-favorable mode: use dedicated system prompt built from clarification context
    if party_favorable_context and isinstance(party_favorable_context, dict):
        domain_use_case = domain_use_case or "legal"
        logger.info("Party-favorable edit mode activated")
    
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
    models_to_try = [model] + ([MODEL_FALLBACK[model]] if model in MODEL_FALLBACK else [])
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
            final_text = re.sub(r'<save_memory>.*?</save_memory>', '', final_text, flags=re.DOTALL)
            return final_text
        except Exception as e:
            if m != models_to_try[-1]:
                logger.warning("VertexAI: Error with model %s (edit): %s; trying fallback %s", m, e, models_to_try[-1])
                continue
            raise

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


def _extract_thought_summaries(response, domain_use_case="general"):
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
        domain_use_case: Domain to determine language for placeholder header
        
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
                    thought_summaries = _parse_thought_summaries_to_pairs([str(s) for s in summaries] if summaries else [], domain_use_case)
                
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
            thought_summaries = _parse_thought_summaries_to_pairs(raw_summaries, domain_use_case)
            
            # Limit pairs to reasonable number
            if len(thought_summaries) > 10:
                thought_summaries = thought_summaries[:10]
    
    except Exception as e:
        logger.warning(f"Failed to extract thought summaries: {e}")
    
    return thought_summaries, thoughts_text

def chat_vertexai_stream(messages, model="gemini-2.5-flash", domain_use_case="general", user_memories=None, personalization_prompt=None, party_favorable_context=None):
    """
    Generate streaming chat responses using Vertex AI with Gemini.
    
    Args:
        messages: List of message dictionaries
        model: Model to use (default: gemini-2.5-flash)
        domain_use_case: Domain for specialised prompts (default: general)
        user_memories: List of user memory strings (optional)
        personalization_prompt: Pre-formatted personalization context from usage patterns (optional)
    
    Yields:
        Dictionary with keys: 'type' (str), 'content' (str), 'thoughtSummaries' (List[dict]), 'thoughtsText' (str), 'done' (bool)
        Types: 'text' (streaming text), 'thought' (thought summary), 'memory' (detected memory), 'done' (completion), 'error' (error)
    """
    logger.info("im using streaming")
    # Party-favorable mode: use dedicated system prompt built from clarification context
    if party_favorable_context and isinstance(party_favorable_context, dict):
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
    
    logger.info(f"Domain Mode: '{domain_use_case.upper()}' activated (streaming)")
    
    # Get dynamic hyperparameters
    temperature = hyperparameters.get_temperature(domain_use_case, "chat")
    google_search_enabled = hyperparameters.get_google_search_enabled(domain_use_case, "chat")
    url_context_enabled = hyperparameters.get_url_context_enabled(domain_use_case, "chat")
    
    # Configure tools based on Enterprise Web Search and URL Context settings
    tools = []
    if google_search_enabled:
        tools.append(enterprise_web_search_tool)
    
    if url_context_enabled:
        tools.append(url_context_tool)
    
    # Get system instruction (party-favorable overrides domain prompt when context provided)
    if party_favorable_context and isinstance(party_favorable_context, dict):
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
    models_to_try = [model] + ([MODEL_FALLBACK[model]] if model in MODEL_FALLBACK else [])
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
            # Buffer for memory tag detection
            memory_buffer = ""
            inside_memory_tag = False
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
                                    end_tag_match = re.search(r'</save_memory>', memory_buffer)
                                    if end_tag_match:
                                        memory_content = memory_buffer[:end_tag_match.start()].strip()
                                        if memory_content:
                                            logger.info(f"Detected memory: {memory_content}")
                                            yield {'type': 'memory', 'content': memory_content, 'done': False}
                                        else:
                                            logger.warning("Empty memory tag detected, skipping")
                                        memory_buffer = memory_buffer[end_tag_match.end():]
                                        inside_memory_tag = False
                                    else:
                                        break
                                else:
                                    start_tag_match = re.search(r'<save_memory>', memory_buffer)
                                    if start_tag_match:
                                        chunk_to_yield += memory_buffer[:start_tag_match.start()]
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
                final_text = re.sub(r'<save_memory>.*?</save_memory>', '', final_text, flags=re.DOTALL)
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
                        # Try to extract grounding metadata from the last chunk for Google Search logging
                        try:
                            if last_chunk_with_metadata:
                                # Log Google Search activation and visited sites directly from the chunk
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
                chunk_payload = {
                    'type': 'done',
                    'content': final_text,
                    'accumulated': final_text,
                    'thoughtSummaries': thought_summaries,
                    'thoughtsText': accumulated_thoughts,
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
            yield {
                'type': 'error',
                'content': f"I apologize, but I encountered an error: {str(e)}. Please try again.",
                'done': True
            }

def edit_vertexai_stream(prompt, model="gemini-2.5-flash", domain_use_case="general", user_memories=None, personalization_prompt=None, party_favorable_context=None):
    """
    Generate streaming edited content using Vertex AI with Gemini.
    
    Args:
        prompt: User's editing prompt
        model: Model to use (default: gemini-2.5-flash)
        domain_use_case: Domain for specialised prompts (default: general)
        user_memories: List of user memory strings (optional)
        personalization_prompt: Pre-formatted personalization context (optional)
    
    Yields:
        Dictionary with keys: 'type' (str), 'content' (str), 'thoughtSummaries' (List[dict]), 'thoughtsText' (str), 'done' (bool)
        Types: 'text' (streaming text), 'thought' (thought summary), 'memory' (detected memory), 'done' (completion), 'error' (error)
    """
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
    models_to_try = [model] + ([MODEL_FALLBACK[model]] if model in MODEL_FALLBACK else [])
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
            memory_buffer = ""
            inside_memory_tag = False
            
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
                                    end_tag_match = re.search(r'</save_memory>', memory_buffer)
                                    if end_tag_match:
                                        memory_content = memory_buffer[:end_tag_match.start()].strip()
                                        if memory_content:
                                            logger.info(f"Detected memory (edit): {memory_content}")
                                            yield {'type': 'memory', 'content': memory_content, 'done': False}
                                        memory_buffer = memory_buffer[end_tag_match.end():]
                                        inside_memory_tag = False
                                    else:
                                        break
                                else:
                                    start_tag_match = re.search(r'<save_memory>', memory_buffer)
                                    if start_tag_match:
                                        chunk_to_yield += memory_buffer[:start_tag_match.start()]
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
                final_text = re.sub(r'<save_memory>.*?</save_memory>', '', final_text, flags=re.DOTALL)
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
                        # Try to extract grounding metadata from the last chunk for Google Search logging
                        try:
                            if last_chunk_with_metadata:
                                # Log Google Search activation and visited sites directly from the chunk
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
                chunk_payload = {
                    'type': 'done',
                    'content': final_text,
                    'accumulated': final_text,
                    'thoughtSummaries': thought_summaries,
                    'thoughtsText': accumulated_thoughts,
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
            yield {
                'type': 'error',
                'content': f"I apologize, but I encountered an error: {str(e)}. Please try again.",
                'done': True
            }

def refine_prompt_vertexai(user_prompt, model="gemini-2.5-pro"):
    """
    Refine a user prompt using Gemini 3.1 Pro (preview); falls back to Gemini 2.5 Pro if unreachable.
    
    Args:
        user_prompt: The user's original prompt
        model: Model to use (default: gemini-2.5-pro)
    
    Returns:
        Refined prompt text
    """
    logger.info(f"VertexAI: Refining prompt with {model}. User prompt (first 200 chars): {user_prompt[:200]}...")
    system_instruction = system_prompts.get_prompt_refinement_prompt()
    messages = [{"role": "user", "parts": [{"text": user_prompt}]}]
    models_to_try = [model] + ([MODEL_FALLBACK[model]] if model in MODEL_FALLBACK else [])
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

def check_definitions_vertexai(document_text, model="gemini-2.5-pro"):
    """
    Check definitions in a document using Vertex AI (Gemini 3.1 Pro preview; fallback to 2.5 Pro).
    
    Args:
        document_text: The full text of the legal document
        model: Model to use (default: gemini-2.5-pro)
    
    Returns:
        JSON string containing defined terms analysis
    """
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

    def _repair_definitions_json(raw_text: str):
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
                model=model,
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

    models_to_try = [model] + ([MODEL_FALLBACK[model]] if model in MODEL_FALLBACK else [])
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
                    response_mime_type="application/json",
                    thinking_config=ThinkingConfig(),
                ),
            )
            if not response or not response.text:
                if m != models_to_try[-1]:
                    logger.warning("VertexAI: Empty response for definitions (model %s), trying fallback %s", m, models_to_try[-1])
                    continue
                return "{}"
            raw_text = response.text.strip()
            raw_text = _sanitize_json_text(raw_text)
            parsed = _normalize_definitions_result(raw_text)
            if not parsed:
                parsed = _repair_definitions_json(raw_text)
            if not parsed:
                parsed = {"definedTerms": [], "unusedDefinedTerms": [], "undefinedTerms": []}
            return json.dumps(parsed)
        except Exception as e:
            if m != models_to_try[-1]:
                logger.warning("VertexAI: Error checking definitions with model %s: %s; trying fallback %s", m, e, models_to_try[-1])
                continue
            logger.error(f"VertexAI: Error checking definitions: {e}", exc_info=True)
            return "{}"
    return "{}"


def check_grammar_vertexai(document_text, model="gemini-2.5-pro"):
    """
    Check grammar, spelling, and syntax in a document using Vertex AI (Gemini 3.1 Pro preview; fallback to 2.5 Pro).

    Args:
        document_text: The full text of the document
        model: Model to use (default: gemini-2.5-pro)

    Returns:
        JSON string containing spellingIssues, syntaxIssues, grammarIssues
    """
    logger.info(f"VertexAI: Checking grammar with {model}. Doc length: {len(document_text)}")

    system_instruction = system_prompts.get_grammar_check_prompt()
    # Tell the model that line/paragraph breaks are preserved so it does not flag cross-line text as run-ons
    user_text = (
        "The document text below preserves line and paragraph breaks (newlines). "
        "Do not flag as syntax or grammar errors text that is correctly split across lines or paragraphs.\n\n"
        + document_text
    )
    messages = [{"role": "user", "parts": [{"text": user_text}]}]

    models_to_try = [model] + ([MODEL_FALLBACK[model]] if model in MODEL_FALLBACK else [])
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


def check_references_vertexai(document_text, model="gemini-2.5-pro"):
    """
    Check cross-references in a document using Vertex AI (Gemini 3.1 Pro preview; fallback to 2.5 Pro).
    
    Args:
        document_text: The full text of the legal document
        model: Model to use (default: gemini-2.5-pro)
    
    Returns:
        JSON string containing reference analysis
    """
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

    def _repair_reference_json(raw_text: str):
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
                model=model,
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

    models_to_try = [model] + ([MODEL_FALLBACK[model]] if model in MODEL_FALLBACK else [])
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
                    response_mime_type="application/json",
                    thinking_config=ThinkingConfig(),
                ),
            )
            if not response or not response.text:
                if m != models_to_try[-1]:
                    logger.warning("VertexAI: Empty response for references (model %s), trying fallback %s", m, models_to_try[-1])
                    continue
                return "{}"
            raw_text = _sanitize_json_text(response.text.strip())
            parsed = _normalize_reference_result(raw_text)
            if not parsed:
                parsed = _repair_reference_json(raw_text)
            if not parsed:
                parsed = {"mistakenCrossReferences": [], "nonExistentClauseReferences": [], "manualTextCrossReferences": []}
            return json.dumps(parsed)
        except Exception as e:
            if m != models_to_try[-1]:
                logger.warning("VertexAI: Error checking references with model %s: %s; trying fallback %s", m, e, models_to_try[-1])
                continue
            logger.error(f"VertexAI: Error checking references: {e}", exc_info=True)
            return "{}"
    return "{}"


def check_legal_vertexai(document_text, model="gemini-2.5-pro"):
    """
    Check legislation/statutes/points of law using Vertex AI with Google Search.
    Uses Gemini 3.1 Pro (preview); falls back to Gemini 2.5 Pro if unreachable.

    Args:
        document_text: The full text of the legal document
        model: Model to use (default: gemini-2.5-pro)

    Returns:
        JSON string containing wrongReferencing and wrongLawCited arrays
    """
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

    def _repair_legal_json(raw_text: str):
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
                model=model,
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

    models_to_try = [model] + ([MODEL_FALLBACK[model]] if model in MODEL_FALLBACK else [])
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
                    response_mime_type="application/json",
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
                parsed = _repair_legal_json(raw_text)
            if not parsed:
                parsed = {"wrongReferencing": [], "wrongLawCited": []}
            return json.dumps(parsed)
        except Exception as e:
            if m != models_to_try[-1]:
                logger.warning("VertexAI: Error checking legal with model %s: %s; trying fallback %s", m, e, models_to_try[-1])
                continue
            logger.error(f"VertexAI: Error checking legal: {e}", exc_info=True)
            return "{}"
    return "{}"


def detect_sections_vertexai(document_text, paragraphs, model="gemini-2.5-pro"):
    """
    Detect document sections using Vertex AI when headings are not available (Gemini 3.1 Pro preview; fallback to 2.5 Pro).
    
    Args:
        document_text: The full text of the legal document
        paragraphs: List of paragraph texts with their indices
        model: Model to use (default: gemini-2.5-pro)
    
    Returns:
        JSON string containing section information
    """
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

    models_to_try = [model] + ([MODEL_FALLBACK[model]] if model in MODEL_FALLBACK else [])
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
            if not parsed:
                parsed = {"sections": []}
            return json.dumps(parsed)
        except Exception as e:
            if m != models_to_try[-1]:
                logger.warning("VertexAI: Error detecting sections with model %s: %s; trying fallback %s", m, e, models_to_try[-1])
                continue
            logger.error(f"VertexAI: Error detecting sections: {e}", exc_info=True)
            return "{}"
    return "{}"

def categorize_uncategorized_usages_vertexai(term, usages, document_text, model="gemini-2.5-pro"):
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

    models_to_try = [model] + ([MODEL_FALLBACK[model]] if model in MODEL_FALLBACK else [])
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
            if not parsed:
                parsed = {"categories": []}
            return json.dumps(parsed)
        except Exception as e:
            if m != models_to_try[-1]:
                logger.warning("VertexAI: Error categorizing usages with model %s: %s; trying fallback %s", m, e, models_to_try[-1])
                continue
            logger.error(f"VertexAI: Error categorizing usages: {e}", exc_info=True)
            return "{}"
    return "{}"