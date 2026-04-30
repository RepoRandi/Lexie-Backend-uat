"""
LlamaIndex API Integration for Lexie
===================================

This module provides API endpoints that integrate LlamaIndex RAG
with the existing Lexie backend infrastructure.
"""

import os
import logging
import re
import json
from typing import List, Dict, Any, Optional
from fastapi import APIRouter, HTTPException, UploadFile, File, Form
from pydantic import BaseModel
import tempfile
import shutil
from pathlib import Path

from localRAG.llamaindex_rag import LlamaIndexRAG, DEFAULT_CONFIG
from helper import process_document
import pandas as pd
from vertexai_helper import chat_vertexai

logger = logging.getLogger(__name__)

# Initialize router
router = APIRouter(prefix="/llamaindex", tags=["llamaindex"])

# Global RAG instance
rag_instance: Optional[LlamaIndexRAG] = None

# Configuration
LLAMAINDEX_ENABLED = True
LLAMAINDEX_CONFIG = "default"

def get_rag_instance() -> LlamaIndexRAG:
    """Get or create RAG instance"""
    global rag_instance
    
    if rag_instance is None:
        rag_instance = LlamaIndexRAG(DEFAULT_CONFIG)
        logger.info("✅ Initialized LlamaIndex RAG instance")
    
    return rag_instance

# Pydantic models
class QueryRequest(BaseModel):
    query: str
    top_k: int = 5
    include_sources: bool = True

class SimilarityRequest(BaseModel):
    query: str
    top_k: int = 5

class DocumentUploadRequest(BaseModel):
    file_ids: List[str]
    process_immediately: bool = True

class IndexStatsResponse(BaseModel):
    total_documents: int
    vector_store_type: str
    embedding_model: str
    llm: str
    chunk_size: int
    chunk_overlap: int

# API Endpoints

@router.get("/health")
async def health_check():
    """Health check endpoint"""
    if not LLAMAINDEX_ENABLED:
        raise HTTPException(status_code=503, detail="LlamaIndex is disabled")
    
    try:
        rag = get_rag_instance()
        stats = rag.get_index_stats()
        return {
            "status": "healthy",
            "llamaindex_enabled": True,
            "config": LLAMAINDEX_CONFIG,
            "stats": stats
        }
    except Exception as e:
        logger.error(f"❌ Health check failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/query")
async def query_documents(request: QueryRequest):
    """Query documents using LlamaIndex RAG"""
    if not LLAMAINDEX_ENABLED:
        raise HTTPException(status_code=503, detail="LlamaIndex is disabled")
    
    try:
        rag = get_rag_instance()
        result = rag.query(
            query_text=request.query,
            top_k=request.top_k
        )
        
        # Format response to match existing API
        response = {
            "response": result["response"],
            "sources": result.get("source_nodes", []) if request.include_sources else [],
            "metadata": result.get("metadata", {})
        }
        
        logger.info(f"✅ Processed LlamaIndex query: {request.query[:50]}...")
        return response
        
    except Exception as e:
        logger.error(f"❌ Query failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/similarity")
async def find_similar_documents(request: SimilarityRequest):
    """Find similar documents without generating response"""
    if not LLAMAINDEX_ENABLED:
        raise HTTPException(status_code=503, detail="LlamaIndex is disabled")
    
    try:
        rag = get_rag_instance()
        results = rag.get_similar_documents(
            query_text=request.query,
            top_k=request.top_k
        )
        
        # Format response to match existing API
        formatted_results = []
        for result in results:
            formatted_results.append({
                "text": result["text"],
                "score": result.get("score"),
                "metadata": result.get("metadata", {}),
                "rank": result.get("rank", 0)
            })
        
        logger.info(f"✅ Found {len(formatted_results)} similar documents")
        return {"contexts": formatted_results}
        
    except Exception as e:
        logger.error(f"❌ Similarity search failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/upload-document")
async def upload_document(file: UploadFile = File(...)):
    """Upload and process a document for LlamaIndex"""
    if not LLAMAINDEX_ENABLED:
        raise HTTPException(status_code=503, detail="LlamaIndex is disabled")
    
    try:
        logger.info(f"📄 Uploading document: {file.filename}")
        
        # Process document directly
        processed_text = await process_document(file)
        
        if not processed_text:
            raise HTTPException(status_code=400, detail="Failed to process document")
        
        # Create LlamaIndex Document
        from llama_index.core import Document
        document = Document(
            text=processed_text,
            metadata={
                "filename": file.filename,
                "file_type": file.content_type,
                "upload_timestamp": str(pd.Timestamp.now()),
                "source": "llamaindex_upload"
            }
        )
        
        # Add to RAG index
        rag = get_rag_instance()
        
        # Use asyncio.create_task to properly await the async function
        uploaded_file = await rag.add_documents([document])
        
        logger.info(f"✅ Uploaded and processed document: {file.filename}")
        
        # Return the first file from the uploaded_files list
        if uploaded_file and uploaded_file.get("uploaded_files"):
            first_file = uploaded_file["uploaded_files"][0]
            return {
                "file_id": first_file.get("file_id"),
                "filename": first_file.get("filename"),
                "status": "processed",
                "message": "Document successfully added to LlamaIndex"
            }
        else:
            raise HTTPException(status_code=500, detail="Upload succeeded but no file info returned")
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Error uploading document: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/upload-files") #remember to edit this also 
async def upload_multiple_files(files: List[UploadFile] = File(...)):
    """Upload multiple documents for LlamaIndex"""
    if not LLAMAINDEX_ENABLED:
        raise HTTPException(status_code=503, detail="LlamaIndex is disabled")
    
    try:
        results = []
        rag = get_rag_instance()
        
        for file in files:
            try:
                # Process each file
                processed_text = await process_document(file)
                
                if processed_text:
                    # Create LlamaIndex Documentddd
                    from llama_index.core import Document
                    document = Document(
                        text=processed_text,
                        metadata={
                            "filename": file.filename,
                            "file_type": file.content_type,
                            "upload_timestamp": str(pd.Timestamp.now()),
                            "source": "llamaindex_batch_upload"
                        }
                    )
                    
                    # Add to RAG index
                    response = rag.add_documents([document])
                    results.append({
                        "filename": file.filename,
                        "status": "success",
                        "message": "Document processed successfully"
                    })

                    
                else:
                    results.append({
                        "filename": file.filename,
                        "status": "error",
                        "message": "Failed to process document"
                    })
                    
            except Exception as e:
                logger.error(f"❌ Failed to process {file.filename}: {e}")
                results.append({
                    "filename": file.filename,
                    "status": "error",
                    "message": str(e)
                })
        
        # Persist the index after all uploads
        rag.index.storage_context.persist()
        
        logger.info(f"✅ Processed {len(files)} files for LlamaIndex")
        return {
            "total_files": len(files),
            "results": results,
            "message": "Batch upload completed"
        }
        
    except Exception as e:
        logger.error(f"❌ Batch upload failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/add-documents")
async def add_documents(request: DocumentUploadRequest):
    """Add documents by file IDs (for integration with existing system)"""
    if not LLAMAINDEX_ENABLED:
        raise HTTPException(status_code=503, detail="LlamaIndex is disabled")
    
    try:
        logger.info(f"📝 Request to add {len(request.file_ids)} documents to LlamaIndex")
        
        return {
            "message": "Document addition endpoint - integration needed",
            "file_ids": request.file_ids,
            "status": "pending"
        }
        
    except Exception as e:
        logger.error(f"❌ Add documents failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))



@router.delete("/documents/{document_id}")
async def delete_document(document_id: str):
    """Delete a document from LlamaIndex"""
    if not LLAMAINDEX_ENABLED:
        raise HTTPException(status_code=503, detail="LlamaIndex is disabled")
    
    try:
        rag = get_rag_instance()
        rag.delete_documents([document_id])
        
        logger.info(f"✅ Deleted document: {document_id}")
        return {
            "document_id": document_id,
            "status": "deleted",
            "message": "Document successfully removed from LlamaIndex"
        }
        
    except Exception as e:
        logger.error(f"❌ Delete document failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

class TopKChunksRequest(BaseModel):
    query: str
    file_ids: List[str]

@router.post("/documents/get-top-k-chunks")
async def get_documents_top_k_chunks(request_body: TopKChunksRequest):
    if not LLAMAINDEX_ENABLED:
        raise HTTPException(status_code = 503, detail="LlamaIndex is disabled")

    try:
        rag = get_rag_instance()
        resp = rag.get_top_k_chunks(request_body.query, request_body.file_ids)

        if not resp: 
            raise HTTPException(status_code=404, detail="Top-k chunks cannot be retrieved")

        result = []

        for doc_id, data in resp.get('per_document_metadata', {}).items():
            doc_name = data['filename']
            doc_entry= {
                "document_name": doc_name,
                "chunks": data['texts']
            }
            result.append(doc_entry)

        # return resp
        return result

    except HTTPException:
        raise

    except Exception as e:
        logger.error(f"Failed to fetch top-k chunks: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/documents/get-documents-by-id")
async def get_all_documents_by_id(file_ids: List[str]):
    if not LLAMAINDEX_ENABLED:
        raise HTTPException(status_code=503, detail="LlamaIndex is disabled")

    try:
        logger.info(f"Calling for chunkns for the following file_ids {file_ids}")
        rag = get_rag_instance()
        resp = rag.get_document_by_doc_id(file_ids)

        if not resp:
            raise HTTPException(status_code=404, detail="Documents chunks cannot be retrieved")

        return resp

    except HTTPException:
        raise

    except Exception as e:
        logger.error(f" Fetch by fileid failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.delete("/documents/by-filename/{filename}")
async def delete_document_by_filename(filename: str):
    if not LLAMAINDEX_ENABLED: 
        raise HTTPException(status_code=503, detail="LlamaIndex is disabled")
    try: 
        rag = get_rag_instance()
        ok = rag.delete_by_filename(filename)
        if not ok:
            raise HTTPException(status_code=404, detail="Document not found")
        return {
            "filename": filename,
            "status": "deleted", 
            "message": "Document successfully removed from LlamaIndex"
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Delete by filename failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/stats")
async def get_index_stats():
    """Get LlamaIndex statistics"""
    if not LLAMAINDEX_ENABLED:
        raise HTTPException(status_code=503, detail="LlamaIndex is disabled")
    
    try:
        rag = get_rag_instance()
        stats = rag.get_index_stats()
        
        return IndexStatsResponse(**stats)
        
    except Exception as e:
        logger.error(f"❌ Get stats failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/reindex")
async def reindex_documents():
    """Reindex all documents (useful after configuration changes)"""
    if not LLAMAINDEX_ENABLED:
        raise HTTPException(status_code=503, detail="LlamaIndex is disabled")
    
    try:
        logger.info("🔄 Reindex request received")
        
        return {
            "message": "Reindexing endpoint - implementation needed",
            "status": "pending"
        }
        
    except Exception as e:
        logger.error(f"❌ Reindex failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Migration endpoints for transitioning from Google Cloud RAG

@router.post("/migrate-from-google-rag")
async def migrate_from_google_rag():
    """Migrate documents from Google Cloud RAG to LlamaIndex"""
    if not LLAMAINDEX_ENABLED:
        raise HTTPException(status_code=503, detail="LlamaIndex is disabled")
    
    try:
        logger.info("🔄 Migration from Google Cloud RAG requested")
        
        return {
            "message": "Migration endpoint - implementation needed",
            "status": "pending",
            "note": "This would migrate documents from Google Cloud RAG to LlamaIndex"
        }
        
    except Exception as e:
        logger.error(f"❌ Migration failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/migration-status")
async def get_migration_status():
    """Get status of migration from Google Cloud RAG"""
    if not LLAMAINDEX_ENABLED:
        raise HTTPException(status_code=503, detail="LlamaIndex is disabled")
    
    try:
        return {
            "migration_status": "not_started",
            "migrated_documents": 0,
            "total_documents": 0,
            "message": "Migration status endpoint - implementation needed"
        }
        
    except Exception as e:
        logger.error(f"❌ Get migration status failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

class UnifiedChatRequest(BaseModel):
    user_message: str
    attached_doc_ids: List[str] = []
    model: Optional[str] = "gemini-2.5-flash"
    domain_use_case: Optional[str] = "general"
    # regeneration: Boolean = false

class UnifiedChatResponse(BaseModel):
    intent: str
    confidence: float

class IntentClassificationRequest(BaseModel):
    user_message: str
    model: Optional[str] = "gemini-2.5-flash"

async def classify_intent(
    user_message: str,
    model: str = "gemini-2.5-flash"
) -> Dict[str, str]:

        classification_prompt = f"""
        You are an AI model that decides whether a user's question is a Summary question or a Non-Summary question. 

        A Summary question is one that asks for an overall understanding or big-picture view of the entire document. These questions do not need retrieval of specific sections because they rely on the model's comprehension of the document as a whole. 

        A Non-Summary question, on the other hand, is one that asks for something specific within the document, such as the meaning of a paragraph, the name of a person, or the contents of a section. These questions require retrieval-augmented generation (RAG) so the model can look up the exact portion of text to answer accurately.

        When in doubt, ask yourself this: Can this question be answered by understanding the whole document at once, or does it require finding a specific passage or fact? If it is the first, classify it as Summary. If it is the second, classify it as Non-Summary.

        Be especially careful with questions like "What is this document about?" or "What is the main idea of this paper?" — even though they may sound specific, they actually need a full understanding of the whole document and therefore belong to the Summary category.

        Here are some examples to guide your reasoning:

        "What is this document about?" → Summary (It asks for an overall understanding of the whole document.)
        "Summarise the key points in this report." → Summary (Needs a big-picture overview.)
        "What are the main conclusions drawn by the author?" → Summary (Looks for overall synthesis.)
        "List all the names of the people mentioned." → Non-Summary (Looks for specific details.)
        "According to paragraph 4, what problem does the author discuss?" → Non-Summary (Targets a specific part.)
        "What does the document say under the heading 'Obligations'?" → Non-Summary (Asks for a specific section.)
        "What themes run throughout this policy?" → Summary (Requires broad understanding.)
        "In clause 3, what rights are given to the buyer?" → Non-Summary (Requires retrieval of a particular clause.)
        "Provide a short abstract of this article." → Summary (Needs overall comprehension.)
        "Who signed the agreement?" → Non-Summary (Fact-based lookup.)

        Strictly return your answer in this JSON format:
        {{
        "intent": "Summary" or "Non-Summary",
        "reason": "Explain briefly why it fits this category."
        }}

        Here is the user's message: {user_message}
        """

        try:
            result = chat_vertexai(
                [{'role': 'user', 'parts': [{'text': classification_prompt}]}],
                model,
                'general'
            )

            cleaned_response = re.sub(r'```json|```', '', result).strip()
            parsed_result = json.loads(cleaned_response)
            logger.info(f"my result is: {result}")
            logger.info(f"and my cleaned response is: {cleaned_response}")
            logger.info(f"and parsed result is: {parsed_result}")
            
            # Validate response
            if 'intent' not in parsed_result or parsed_result['intent'] not in ['Summary', 'Non-Summary']:
                raise ValueError('Invalid intent classification')
            
            logger.info(f"✅ Intent classified as: {parsed_result['intent']}")

            return {
                "intent": parsed_result['intent'],
                "reason": parsed_result.get('reason', '')
            }

        except Exception as e:
            logger.warning(f"Intent classification failed. Using fallback: {e}")
            return{
                "intent": "Summary",
                "confidence": 0.0
            }
            

@router.post("/unified-chat")
async def unified_chat(request: UnifiedChatRequest):
    logger.info(f"my request: {request}")

    try:

        response = await classify_intent(request.user_message, request.model)
        intent = response['intent']
        logger.info(f"my returned intent is: {response} and my intent is {intent}")

        if intent == 'Summary':
            try:
                document_chunks = await get_all_documents_by_id(request.attached_doc_ids)

            except Exception as e:
                logger.error(f"Failed to call get_all_documents_by_id due to {e}")

        else:
            try:
                top_k_request = TopKChunksRequest(
                    query=request.user_message,
                    file_ids=request.attached_doc_ids
                )
                document_chunks = await get_documents_top_k_chunks(top_k_request)

            except Exception as e:
                logger.error(f"Failed to call get_documents_top_k_chunks due to {e}")

        
        doc_texts = []
        relevant_chunks = ''
        for obj in document_chunks:  
            paragraph = f"The following chunks are from the document: {obj['document_name']}\n"
            
            for txt in obj['chunks']:
                paragraph += txt + '\n'
            
            doc_texts.append(paragraph)

        relevant_chunks += '\n\n--- END OF DOCUMENT ---\n\n'.join(doc_texts)
        # logger.info(f"my relevant chunks {relevant_chunks}")

        return {
            "chunks": relevant_chunks,
            "type": intent
        }

    except Exception as e:
        logger.error(f"❌ Unified chat endpoint failed: {e}")
        raise HTTPException(status_code=500, detail=f"Unified chat failed: {e}")



