"""
Token Manager for Chat Service
Handles token estimation, counting, and message truncation
"""

from typing import List, Dict, Any, Tuple
from shared.config.logger import get_logger

logger = get_logger(__name__)


class TokenManager:
    """Manages token operations for chat messages"""
    
    # Approximation: ~4 characters per token (common for English text)
    CHARS_PER_TOKEN = 4
    
    @staticmethod
    def estimate_tokens(text: str) -> int:
        """
        Estimate token count for a text string
        
        Args:
            text: Text string to estimate tokens for
            
        Returns:
            Estimated token count
        """
        if not text or not isinstance(text, str):
            return 0
        
        return max(1, (len(text) + TokenManager.CHARS_PER_TOKEN - 1) // TokenManager.CHARS_PER_TOKEN)
    
    @staticmethod
    def count_message_tokens(messages: List[Dict[str, Any]]) -> int:
        """
        Count total tokens for an array of messages
        
        Args:
            messages: List of message dictionaries with 'content' field
            
        Returns:
            Total estimated token count
        """
        if not messages or not isinstance(messages, list):
            return 0
        
        total = 0
        for msg in messages:
            if msg and isinstance(msg, dict):
                content = msg.get("content", "")
                if content and isinstance(content, str):
                    total += TokenManager.estimate_tokens(content)
        
        return total
    
    @staticmethod
    def truncate_messages(
        messages: List[Dict[str, Any]],
        max_tokens: int = 100000
    ) -> Tuple[List[Dict[str, Any]], int]:
        """
        Truncate messages to fit within token limit
        Preserves: document messages, context messages, and recent conversation messages
        Only affects the API payload, not the cached messages
        
        Args:
            messages: List of message dictionaries
            max_tokens: Maximum token limit (default 100,000)
            
        Returns:
            (truncated_messages_array, removed_conversation_message_count)
        """
        if not messages or not isinstance(messages, list) or len(messages) == 0:
            return messages, 0
        
        total_tokens = TokenManager.count_message_tokens(messages)
        
        # If under limit, return as-is
        if total_tokens <= max_tokens:
            return messages, 0
        
        # Separate messages into categories
        document_messages = []
        context_messages = []
        conversation_messages = []
        
        for msg in messages:
            if not msg or not isinstance(msg, dict):
                continue
            
            role = msg.get("role", "")
            content = msg.get("content", "")
            
            # Document messages have role 'model' and contain document content indicator
            if role == 'model' and content and 'Below is the content of the document' in content:
                document_messages.append(msg)
            # Context messages have role 'model' but don't contain document indicator
            elif role == 'model' and content and 'Below is the content of the document' not in content:
                context_messages.append(msg)
            else:
                conversation_messages.append(msg)
        
        # Always preserve document and context messages
        preserved_messages = document_messages + context_messages
        preserved_tokens = TokenManager.count_message_tokens(preserved_messages)
        remaining_token_budget = max_tokens - preserved_tokens
        
        # If preserved messages already exceed limit, we have a problem
        if remaining_token_budget <= 0:
            logger.warn('Document/context messages exceed token limit, sending as-is', {
                "preserved_tokens": preserved_tokens,
                "max_tokens": max_tokens
            })
            return messages, 0
        
        # Keep most recent conversation messages that fit within budget
        # Work backwards from the end (most recent)
        kept_messages = []
        current_tokens = 0
        
        for i in range(len(conversation_messages) - 1, -1, -1):
            msg = conversation_messages[i]
            msg_tokens = TokenManager.estimate_tokens(msg.get("content", ""))
            
            if current_tokens + msg_tokens <= remaining_token_budget:
                kept_messages.insert(0, msg)  # Add to beginning to maintain order
                current_tokens += msg_tokens
            else:
                # Can't fit this message, stop
                break
        
        truncated_messages = preserved_messages + kept_messages
        removed_count = len(conversation_messages) - len(kept_messages)
        
        if removed_count > 0:
            logger.info('Truncated messages for API call', {
                "original_count": len(messages),
                "truncated_count": len(truncated_messages),
                "removed_count": removed_count,
                "original_tokens": total_tokens,
                "truncated_tokens": TokenManager.count_message_tokens(truncated_messages),
                "max_tokens": max_tokens
            })
        
        return truncated_messages, removed_count

    @staticmethod
    def append_truncation_memory_hint(
        messages: List[Dict[str, Any]],
        removed_conversation_count: int,
    ) -> List[Dict[str, Any]]:
        """
        When older conversation turns were dropped, nudge the model to emit an issue_summary memory.
        Appends to the last user message so role ordering stays valid.
        """
        if removed_conversation_count <= 0 or not messages:
            return messages
        hint = (
            "\n\n[System note: Earlier conversation turns were omitted to fit the context window. "
            "If this thread is an ongoing issue, you may first save a brief ongoing-state summary using "
            '<save_memory type="issue_summary" scope="conversation">…</save_memory> '
            "then answer the user’s request.]"
        )
        for i in range(len(messages) - 1, -1, -1):
            if messages[i].get("role") == "user":
                msg = dict(messages[i])
                msg["content"] = (msg.get("content") or "") + hint
                messages[i] = msg
                break
        return messages

