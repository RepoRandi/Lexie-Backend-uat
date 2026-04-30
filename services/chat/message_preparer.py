"""
Message Preparer for Chat Service
Assembles messages for AI calls, handles context, and filters messages
"""

from typing import List, Dict, Any, Optional
from datetime import datetime, timezone
import json
from shared.config.logger import get_logger
from .document_processor import DocumentProcessor
from .token_manager import TokenManager

logger = get_logger(__name__)


class MessagePreparer:
    """Prepares messages for AI API calls"""
    
    @staticmethod
    def filter_valid_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Filter out invalid messages
        
        Args:
            messages: List of message dictionaries
            
        Returns:
            Filtered list of valid messages
        """
        if not messages:
            return []
        
        valid_messages = []
        for msg in messages:
            if not msg or not isinstance(msg, dict):
                continue
            
            content = msg.get("content", "")
            if not content or not isinstance(content, str):
                continue
            
            valid_messages.append(msg)
        
        return valid_messages
    
    @staticmethod
    def map_role_for_ai(role: str) -> str:
        """
        Map message role for AI API
        Maps 'assistant' to 'model' for Vertex AI compatibility
        
        Args:
            role: Original message role
            
        Returns:
            Mapped role for AI API
        """
        if role == 'assistant':
            return 'model'
        return role
    
    @staticmethod
    def assemble_message_array(
        document_message: Optional[Dict[str, str]],
        context_messages: List[Dict[str, Any]],
        conversation_messages: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Assemble message array in correct order
        
        Order: document message → context messages → conversation messages
        
        Args:
            document_message: Document content message (optional)
            context_messages: Context messages (optional)
            conversation_messages: Conversation history messages
            
        Returns:
            Assembled message array
        """
        all_messages = []
        
        # Add document message first if available
        if document_message:
            all_messages.append(document_message)
        
        # Add context messages
        if context_messages:
            all_messages.extend(context_messages)
        
        # Add conversation messages
        all_messages.extend(conversation_messages)
        
        # Filter and map roles
        valid_messages = MessagePreparer.filter_valid_messages(all_messages)
        
        # Map roles for AI API
        formatted_messages = []
        for msg in valid_messages:
            formatted_msg = {
                "role": MessagePreparer.map_role_for_ai(msg.get("role", "user")),
                "content": msg.get("content", "")
            }
            formatted_messages.append(formatted_msg)
        
        return formatted_messages
    
    @staticmethod
    def filter_conversation_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Filter conversation messages based on business rules
        
        Filters out:
        - Greeting messages (isGreeting flag)
        - Invalid roles (only keep 'user' and 'assistant' roles)
        - Messages marked as doNotCache (for API calls)
        
        Args:
            messages: List of message dictionaries
            
        Returns:
            Filtered conversation messages
        """
        if not messages:
            return []
        
        filtered = []
        for msg in messages:
            if not msg or not isinstance(msg, dict):
                continue
            
            # Skip greeting messages
            if msg.get("isGreeting", False):
                continue
            
            # Only include user and assistant messages for conversation
            role = msg.get("role", "")
            if role not in ["user", "assistant"]:
                continue
            
            # Skip messages marked as doNotCache (these are temporary UI messages)
            if msg.get("doNotCache", False):
                continue
            
            filtered.append(msg)
        
        return filtered
    
    @staticmethod
    def combine_prompt_content(
        shortcut_prompt: Optional[str] = None,
        document_context: Optional[str] = None,
        user_message_text: Optional[str] = None,
        prompt_content_for_ai: Optional[str] = None
    ) -> str:
        """
        Combine prompt content from multiple sources
        
        Business logic:
        1. If shortcut_prompt exists, use it as base
        2. If document_context exists, append it after shortcut_prompt
        3. If both shortcut_prompt and document_context exist, combine with newlines
        4. Final content: shortcut_prompt (if exists) + document_context (if exists)
        5. For user message: use prompt_content_for_ai if provided, otherwise use user_message_text
        
        Args:
            shortcut_prompt: Shortcut prompt content (optional)
            document_context: Document context from RAG/ADI (optional)
            user_message_text: Original user message text (optional)
            prompt_content_for_ai: Pre-formatted prompt content (optional)
            
        Returns:
            Combined prompt content for user message
        """
        # Determine which content to use for user message
        # If prompt_content_for_ai is provided, it may already contain document context
        # Otherwise, use user_message_text
        user_content = prompt_content_for_ai if prompt_content_for_ai else user_message_text
        
        # Combine shortcut prompt and document context
        # Business logic: shortcut_prompt takes precedence, then document_context
        combined_context = ""
        
        if shortcut_prompt and shortcut_prompt.strip():
            combined_context = shortcut_prompt.strip()
        
        if document_context and document_context.strip():
            if combined_context:
                # Combine: shortcut prompt + document context (matching frontend logic)
                combined_context = f"{combined_context}\n\n{document_context.strip()}"
            else:
                combined_context = document_context.strip()
        
        # If we have combined context, use it as the final content
        # Otherwise, use the user content (which may already contain document context from prompt_content_for_ai)
        if combined_context:
            # If prompt_content_for_ai was provided, it might already have "User Message:" prefix
            # Check if user_content already contains the combined context
            if prompt_content_for_ai and document_context and document_context in prompt_content_for_ai:
                # prompt_content_for_ai already has document context, just add shortcut if needed
                if shortcut_prompt and shortcut_prompt not in prompt_content_for_ai:
                    return f"{shortcut_prompt.strip()}\n\n{prompt_content_for_ai}"
                return prompt_content_for_ai
            
            # If we have user_content, combine context with user message
            if user_content:
                return f"{combined_context}\n\nUser Message:\n{user_content}"
            # If no user_content but we have document_context, return just the document context
            # (The user message will come from the conversation messages)
            return combined_context
        
        # No combined context, return user content as-is (or empty if no user content)
        return user_content or ""
    
    # Prompt used when document has tracked changes: explain original vs modified for Vertex AI
    TRACKED_CHANGES_DOCUMENT_PROMPT = (
        "The user has provided a Word document that contains **tracked changes** (revisions). "
        "In Word, tracked changes show edits such as insertions and deletions that have not yet been accepted or rejected. "
        "You are given two versions of the same document for context:\n\n"
        "1. **Original document (document_cleaned)**: The underlying content with all tracked changes **rejected**—i.e. the text as it was before the revisions. "
        "Use this as background to understand the starting point.\n\n"
        "2. **Modified document (document_accepted)**: The document with all tracked changes **accepted**—i.e. the revised text as the user likely intends it. "
        "The user is most likely asking about or referring to this modified version when they ask questions, so prioritize this version when answering. "
        "The original is provided so you can give a more holistic answer (e.g. comparing before/after or understanding what changed).\n\n"
    )

    @staticmethod
    def prepare_messages_for_ai(
        conversation_messages: List[Dict[str, Any]],
        document_content: Optional[str] = None,
        document_title: Optional[str] = None,
        context_messages: Optional[List[Dict[str, Any]]] = None,
        shortcut_prompt: Optional[str] = None,
        user_message_text: Optional[str] = None,
        prompt_content_for_ai: Optional[str] = None,
        max_tokens: int = 100000,
        document_cleaned: Optional[str] = None,
        document_accepted: Optional[str] = None,
        document_full_context_optional: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Prepare messages for AI API request

        Handles:
        - Message filtering (greeting exclusion, role filtering)
        - Prompt combination (shortcut + document context)
        - Document message creation (single or dual when tracked changes)
        - Message assembly and token truncation
        
        Args:
            conversation_messages: All conversation messages (will be filtered)
            document_content: Processed document content (optional)
            document_title: Document title (optional)
            context_messages: Additional context messages (optional)
            shortcut_prompt: Shortcut prompt content (optional)
            user_message_text: Original user message text (optional)
            prompt_content_for_ai: Pre-formatted prompt content (optional)
            max_tokens: Maximum token limit for truncation
            document_cleaned: Processed original document (reject tracked changes) when Word has revisions
            document_accepted: Processed modified document (accept tracked changes) when Word has revisions
            document_full_context_optional: Agent only; full document text appended as additional context (RAG + full doc like chatbot)

        Returns:
            Prepared messages array ready for AI
        """
        # Filter conversation messages based on business rules
        filtered_conversation = MessagePreparer.filter_conversation_messages(conversation_messages)
        
        # Prepare context messages list
        context_list = context_messages or []
        
        # Get document context from multiple sources:
        # 1. First check context_messages (RAG/ADI documents)
        # 2. Then use document_content (Word document) if no context_messages
        document_context = None
        if context_list:
            for ctx_msg in context_list:
                ctx_content = ctx_msg.get("content", "")
                if ctx_content and ("Context:" in ctx_content or "promptContentForAI" in str(ctx_msg)):
                    document_context = ctx_content.replace("Context:\n\n", "").strip()
                    logger.info("prepare_messages_for_ai: document_context_source=context_messages", {"context_length": len(document_context or "")})
                    break
        if not document_context and context_list:
            logger.info("prepare_messages_for_ai: document_context_source=none reason=no_context_message_content")

        if not document_context:
            doc_title = document_title or "Current Document"
            has_tracked_changes = (
                document_cleaned is not None
                and document_accepted is not None
                and (document_cleaned.strip() or document_accepted.strip())
            )
            if has_tracked_changes:
                logger.info("prepare_messages_for_ai: document_context_source=tracked_changes_dual", {
                    "document_cleaned_length": len(document_cleaned or ""),
                    "document_accepted_length": len(document_accepted or ""),
                    "doc_title": doc_title,
                })
                document_context = (
                    f'Below is text from the document titled "{doc_title}" that the user has provided for further inspection. '
                    'This document contains **tracked changes** (Word revisions).\n\n'
                    + MessagePreparer.TRACKED_CHANGES_DOCUMENT_PROMPT
                    + "---\n\n**Original document (all tracked changes rejected):**\n\n"
                    + (document_cleaned.strip() or "(empty)")
                    + "\n\n---\n\n**Modified document (all tracked changes accepted):**\n\n"
                    + (document_accepted.strip() or "(empty)")
                )
            elif document_content and document_content.strip():
                logger.info("prepare_messages_for_ai: document_context_source=single_word_document", {
                    "document_content_length": len(document_content.strip()),
                    "doc_title": doc_title,
                })
                document_context = (
                    f'Below is text from the document titled "{doc_title}" that the user has provided for further inspection. '
                    'Focus your response on this specific text.\n\n'
                    f'{document_content.strip()}'
                )
            else:
                logger.info("prepare_messages_for_ai: document_context_source=none", {
                    "reason": "no_document_content" if not document_content else "document_content_empty",
                    "had_document_cleaned": document_cleaned is not None,
                    "had_document_accepted": document_accepted is not None,
                })

        # Agent only: append full document as additional context (so agent receives RAG + full doc like chatbot)
        if document_context and document_full_context_optional and document_full_context_optional.strip():
            document_context = (
                document_context
                + "\n\n---\n\n**Additional context (full document text):**\n\n"
                + document_full_context_optional.strip()
            )
            logger.info("prepare_messages_for_ai: appended document_full_context_optional", {
                "additional_length": len(document_full_context_optional.strip()),
            })

        # Don't create separate document message - we'll combine document_content into user message
        document_message = None
        
        # Handle prompt combination for the most recent user message
        # Always combine if we have any prompts or document context
        if filtered_conversation and (shortcut_prompt or prompt_content_for_ai or user_message_text or document_context):
            # Find the last user message to get its content
            last_user_index = None
            last_user_content = None
            for i in range(len(filtered_conversation) - 1, -1, -1):
                if filtered_conversation[i].get("role") == "user":
                    last_user_index = i
                    last_user_content = filtered_conversation[i].get("content", "")
                    break
            
            # Use the actual user message content from conversation if user_message_text not provided
            effective_user_message = user_message_text if user_message_text else last_user_content
            
            # Combine prompt content
            combined_content = MessagePreparer.combine_prompt_content(
                shortcut_prompt=shortcut_prompt,
                document_context=document_context,
                user_message_text=effective_user_message,
                prompt_content_for_ai=prompt_content_for_ai
            )
            
            # Update the last user message with combined content
            if combined_content and last_user_index is not None:
                # Get the original user message content
                original_user_content = filtered_conversation[last_user_index].get("content", "")
                
                # If combined_content already includes "User Message:", replace entirely
                # Otherwise, prepend document context to existing user message
                if "User Message:" in combined_content:
                    # Combined content already has the user message, use it as-is
                    filtered_conversation[last_user_index] = {
                        **filtered_conversation[last_user_index],
                        "content": combined_content
                    }
                elif original_user_content and original_user_content not in combined_content:
                    # Prepend document context to existing user message
                    filtered_conversation[last_user_index] = {
                        **filtered_conversation[last_user_index],
                        "content": f"{combined_content}\n\nUser Message:\n{original_user_content}"
                    }
                else:
                    # No original content or content already included, use combined content as-is
                    filtered_conversation[last_user_index] = {
                        **filtered_conversation[last_user_index],
                        "content": combined_content
                    }
            elif combined_content and last_user_index is None:
                # No user message found - this shouldn't happen, but log it
                logger.warning("Document context available but no user message found in conversation to attach it to")
        
        # Assemble message array
        all_messages = MessagePreparer.assemble_message_array(
            document_message,
            context_list,
            filtered_conversation
        )
        
        # Apply token truncation
        truncated_messages, removed_conversation = TokenManager.truncate_messages(all_messages, max_tokens)
        truncated_messages = TokenManager.append_truncation_memory_hint(
            truncated_messages, removed_conversation
        )
        
        # Log detailed information about message preparation
        logger.debug('Messages prepared for AI', {
            "total_messages": len(truncated_messages),
            "original_count": len(conversation_messages),
            "filtered_count": len(filtered_conversation),
            "has_document": document_message is not None,
            "has_document_content_param": document_content is not None,
            "document_content_length": len(document_content) if document_content else 0,
            "has_tracked_changes_context": bool(document_cleaned and document_accepted and (document_cleaned.strip() or document_accepted.strip())),
            "has_document_context": document_context is not None,
            "document_context_length": len(document_context) if document_context else 0,
            "context_count": len(context_list),
            "has_shortcut": shortcut_prompt is not None,
            "has_user_message_text": user_message_text is not None,
            "has_prompt_content_for_ai": prompt_content_for_ai is not None,
            "total_tokens": TokenManager.count_message_tokens(truncated_messages)
        })
        
        # Log the last user message content to verify document is included
        if truncated_messages:
            last_user_msg = None
            for msg in reversed(truncated_messages):
                if msg.get("role") == "user":
                    last_user_msg = msg
                    break
            if last_user_msg:
                content_preview = last_user_msg.get("content", "")[:300]
                logger.debug(f"Last user message preview: {content_preview}...")
                logger.debug(f"Last user message contains 'Below is the content': {'Below is the content' in last_user_msg.get('content', '')}")
        
        return truncated_messages

