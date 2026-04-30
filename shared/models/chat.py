"""
Chat service models
"""
from pydantic import BaseModel, field_validator
from typing import List, Optional, Dict, Any, Union

from shared.config.model_config import DEFAULT_MODEL
from shared.memory.prompt_format import UserMemoryItem, coerce_user_memory_list


class InlineImage(BaseModel):
    mime_type: str
    data: str  # base64-encoded image data


class ChatMessage(BaseModel):
    role: str
    content: str
    isGreeting: Optional[bool] = False
    doNotCache: Optional[bool] = False


class ChatRequest(BaseModel):
    messages: List[ChatMessage]
    model: Optional[str] = DEFAULT_MODEL
    domain_use_case: Optional[str] = "general"
    conversation_id: Optional[Union[str, int]] = None
    document_content: Optional[str] = None
    document_title: Optional[str] = None
    # When Word has tracked changes: original (reject all) and modified (accept all) for dual-context prompt
    document_cleaned: Optional[str] = None
    document_accepted: Optional[str] = None
    attached_doc_ids: Optional[List[str]] = None
    conversation_context: Optional[Dict[str, Any]] = None
    user_id: Optional[str] = None
    shortcut_prompt: Optional[str] = None
    user_message_text: Optional[str] = None
    prompt_content_for_ai: Optional[str] = None
    # Agent only: full document text as additional context (RAG + full doc like chatbot)
    document_full_context_optional: Optional[str] = None
    user_memories: Optional[List[Union[str, UserMemoryItem]]] = None
    personalization_context: Optional[Dict] = None
    personalization_prompt: Optional[str] = None
    party_favorable_context: Optional[Dict] = None
    # When set, backend routes to chat ('pure-chat') or edit/mixed ('mixed') without calling classifier
    force_intent: Optional[str] = None  # 'pure-chat' | 'mixed'
    inline_images: Optional[List[InlineImage]] = None

    @field_validator("user_memories", mode="before")
    @classmethod
    def _validate_user_memories(cls, v):
        return coerce_user_memory_list(v)


class DocumentContextRequest(BaseModel):
    """Request model for document processing"""
    raw_content: Optional[str] = ""  # Document content (selection or full document, chosen by frontend)
    document_id: Optional[str] = None
    structure: Optional[Dict[str, Any]] = None  # Document structure information
    title: Optional[str] = None
    options: Optional[Dict[str, Any]] = None
    # When Word has tracked changes: send both versions for chat context (editor unaffected)
    raw_content_cleaned: Optional[str] = None   # Original document (reject all tracked changes)
    raw_content_accepted: Optional[str] = None  # Modified document (accept all tracked changes)


class MessagePreparationRequest(BaseModel):
    """Request model for message preparation"""
    conversation_messages: List[Dict[str, Any]]
    document_content: Optional[str] = None
    document_title: Optional[str] = None
    document_cleaned: Optional[str] = None
    document_accepted: Optional[str] = None
    context_messages: Optional[List[Dict[str, Any]]] = None
    shortcut_prompt: Optional[str] = None
    user_message_text: Optional[str] = None
    prompt_content_for_ai: Optional[str] = None
    max_tokens: int = 100000


class ContextAssemblyRequest(BaseModel):
    """Request model for context assembly"""
    doc_ids: List[str]
    doc_types: List[str]
    user_message: Optional[str] = None


class GenerateTitleRequest(BaseModel):
    """Request model for AI-generated chat title from first exchange"""
    user_query: str
    model_response: str


class OoxmlTrackedChangesRequest(BaseModel):
    """Request model for extracting cleaned/accepted text from Word body OOXML (tracked changes)"""
    ooxml: Optional[str] = None  # Word body OOXML fragment from getOoxml()


class ClassifyUserIntentRequest(BaseModel):
    """Request for user-intent classifier (beta): route chat vs edit from Chat panel."""
    user_query: str
    document_title: Optional[str] = None
    cursor_selection: Optional[str] = None
    domain_use_case: Optional[str] = "general"


class AgentPostprocessRequest(BaseModel):
    """Request for agent output post-processing into tracked-change cards."""
    message_text: str
    paragraph_map: Optional[Dict[str, Any]] = None  # paragraph_id -> text or {text, hash}
    # Fingerprinting support (Phase 1)
    validate_hashes: bool = False  # If true, validate paragraph hashes
    base_state: Optional[Dict[str, Any]] = None  # DocumentBaseState for validation

