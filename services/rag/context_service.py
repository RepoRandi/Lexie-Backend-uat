"""
Document Context Assembly Service
Handles RAG/ADI document context assembly
Moved from frontend for better maintainability
"""

from typing import List, Optional, Dict
import logging
import os

logger = logging.getLogger(__name__)

# Feature flag check
RAG_ENABLED = os.getenv("RAG_ENABLED", "false").lower() == "true"
LLAMAINDEX_ENABLED = os.getenv("LLAMAINDEX_ENABLED", "false").lower() == "true"


class DocumentContextService:
    """Service for assembling document context from RAG and ADI sources"""
    
    @staticmethod
    async def assemble_context(
        doc_ids: List[str],
        doc_types: List[str],
        user_message: Optional[str] = None,
        api_url: Optional[str] = None,
        use_unified_chat: bool = False
    ) -> Dict[str, str]:
        """
        Assemble document context from RAG and ADI documents
        
        Args:
            doc_ids: List of document IDs
            doc_types: List of document types ("RAG" or "ADI") corresponding to doc_ids
            user_message: User's message (for RAG queries)
            api_url: API URL for making requests
            use_unified_chat: Whether to use unified-chat endpoint for RAG
        
        Returns:
            Dictionary with 'promptContentForAI' and 'docTexts'
        """
        if not doc_ids or not doc_types:
            return {
                "promptContentForAI": None,
                "docTexts": []
            }
        
        # Separate RAG and ADI documents
        rag_doc_ids = []
        adi_doc_ids = []
        
        for idx, doc_type in enumerate(doc_types):
            if idx < len(doc_ids):
                if doc_type == "RAG":
                    rag_doc_ids.append(doc_ids[idx])
                elif doc_type == "ADI":
                    adi_doc_ids.append(doc_ids[idx])
        
        doc_texts = []
        
        # Handle RAG documents
        if rag_doc_ids and RAG_ENABLED and api_url:
            try:
                import requests
                
                if use_unified_chat and user_message:
                    # Use unified-chat endpoint for RAG
                    response = requests.post(
                        f"{api_url}/llamaindex/unified-chat",
                        json={
                            "user_message": user_message,
                            "attached_doc_ids": rag_doc_ids,
                            "domain_use_case": "general"
                        },
                        headers={"Content-Type": "application/json"},
                        timeout=30
                    )
                    
                    if response.ok:
                        data = response.json()
                        if "chunks" in data:
                            doc_texts.append(data["chunks"])
                            logger.info(f"Retrieved RAG context for {len(rag_doc_ids)} documents")
                else:
                    # Use get-top-k endpoint for RAG (for summaries)
                    # This would need to be implemented based on your RAG API
                    logger.warning("RAG get-top-k endpoint not yet implemented")
                    
            except Exception as e:
                logger.error(f"Error fetching RAG documents: {e}")
                # Fallback: could try ADI extraction for these documents
        
        # Handle ADI documents
        # Note: ADI document texts should be passed from frontend since they're cached there
        # This service primarily handles the assembly logic
        
        # Format the context
        if doc_texts:
            from prompt_builder import PromptBuilder
            
            # Join all document texts
            combined_text = "\n\n".join(doc_texts)
            
            if user_message:
                prompt_content = f"{combined_text}\n\nUser Message:\n{user_message}"
            else:
                prompt_content = f"Context:\n\n{combined_text}"
            
            logger.info(f"Assembled context from {len(doc_texts)} documents ({len(combined_text)} chars)")
            
            return {
                "promptContentForAI": prompt_content,
                "docTexts": doc_texts
            }
        else:
            return {
                "promptContentForAI": None,
                "docTexts": []
            }
    
    @staticmethod
    def is_rag_enabled() -> bool:
        """Check if RAG is enabled"""
        return RAG_ENABLED
    
    @staticmethod
    def is_llamaindex_enabled() -> bool:
        """Check if LlamaIndex is enabled"""
        return LLAMAINDEX_ENABLED

