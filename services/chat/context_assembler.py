"""
Context Assembler for Chat Service
Handles RAG/ADI document context assembly for chat messages
"""

from typing import List, Optional, Dict, Any
import os
import httpx
from shared.config.logger import get_logger

logger = get_logger(__name__)

# Feature flag check
RAG_ENABLED = os.getenv("RAG_ENABLED", "false").lower() == "true"
LLAMAINDEX_ENABLED = os.getenv("LLAMAINDEX_ENABLED", "false").lower() == "true"


class ContextAssembler:
    """Assembles document context from RAG and ADI sources for chat"""
    
    def __init__(self, api_url: Optional[str] = None):
        """
        Initialize context assembler
        
        Args:
            api_url: Base API URL for making requests to other services
        """
        self.api_url = api_url or os.getenv("API_URL", "http://localhost:8000")
    
    async def assemble_document_context(
        self,
        doc_ids: List[str],
        doc_types: List[str],
        user_message: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Assemble document context from RAG and ADI documents
        
        Args:
            doc_ids: List of document IDs
            doc_types: List of document types ("RAG" or "ADI") corresponding to doc_ids
            user_message: User's message (for RAG queries)
            
        Returns:
            Dictionary with 'docContext', 'promptContentForAI', and 'docTexts'
        """
        if not doc_ids or not doc_types or len(doc_ids) == 0:
            return {
                "docContext": "",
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
        if rag_doc_ids and RAG_ENABLED:
            try:
                if user_message:
                    # Use unified-chat endpoint for RAG
                    endpoint = f"{self.api_url}/llamaindex/unified-chat"
                    async with httpx.AsyncClient(timeout=30.0) as client:
                        response = await client.post(
                            endpoint,
                            json={
                                "user_message": user_message,
                                "attached_doc_ids": rag_doc_ids,
                                "domain_use_case": "general"
                            },
                            headers={"Content-Type": "application/json"}
                        )
                        
                        if response.status_code == 200:
                            data = response.json()
                            if "chunks" in data:
                                doc_texts.append(data["chunks"])
                                logger.info(f"Retrieved RAG context for {len(rag_doc_ids)} documents")
                else:
                    logger.warning("User message required for RAG context assembly")
                    
            except httpx.TimeoutException:
                logger.error("Timeout fetching RAG documents")
            except Exception as e:
                logger.error(f"Error fetching RAG documents: {e}")
        
        # Handle ADI documents
        # Note: ADI documents are cached in frontend, but we can accept them via API
        # For now, ADI document content should be passed from frontend
        # In the future, we could add an endpoint to fetch ADI documents from a backend cache
        
        # Format the context
        if doc_texts:
            combined_text = "\n\n".join(doc_texts)
            doc_context = f"Context:\n\n{combined_text}"
            
            if user_message:
                prompt_content = f"{doc_context}\n\nUser Message:\n{user_message}"
            else:
                prompt_content = doc_context
            
            logger.info(f"Assembled context from {len(doc_texts)} documents ({len(combined_text)} chars)")
            
            return {
                "docContext": doc_context,
                "promptContentForAI": prompt_content,
                "docTexts": doc_texts
            }
        else:
            return {
                "docContext": "",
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

