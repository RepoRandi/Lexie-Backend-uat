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
import uuid
import asyncio
from typing import List, Dict, Any, Optional
from fastapi import APIRouter, HTTPException, UploadFile, File, Form, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool
import tempfile
import shutil
from pathlib import Path

from services.rag.llamaindex.llamaindex_rag import LlamaIndexRAG, DEFAULT_CONFIG
from helper import process_document, process_document_from_path
import pandas as pd
from shared.utils.vertexai_helper import chat_vertexai
from shared.config.model_config import DEFAULT_MODEL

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


def _is_list_number_period(text: str, period_index: int) -> bool:
    """True if the period at period_index is part of list numbering (e.g. '1.' or '2.')."""
    if period_index < 0 or period_index >= len(text) or text[period_index] != '.':
        return False
    j = period_index - 1
    while j >= 0 and text[j] in ' \t':
        j -= 1
    return j >= 0 and text[j].isdigit()


def dedupe_consecutive_citations(text: str) -> str:
    """Collapse consecutive identical bracket citations so [1][1][1] becomes [1]."""
    if not text or not text.strip():
        return text
    # Match a bracket citation [n] followed by one or more identical [n]
    return re.sub(r"(\[\s*(\d+)\s*\])(?:\s*\[\s*\2\s*\])*", r"\1", text)


def decode_html_apostrophe(text: str) -> str:
    """Replace HTML entity &#39; with apostrophe (e.g. in YouTube titles)."""
    if not text or not isinstance(text, str):
        return text
    return text.replace("&#39;", "'")


def move_citations_to_end_of_sentence(text: str) -> str:
    """Move bracket-style citations (e.g. [1], [2]) to after sentence-ending punctuation.

    Citations are placed after . ! ? but not after list numbering (e.g. 1. 2.).
    Consecutive identical citations (e.g. [1][1][1]) are collapsed to [1] first.
    """
    if not text or not text.strip():
        return text
    text = dedupe_consecutive_citations(text)
    citation_pat = re.compile(r'\[\s*\d+(?:\s*,\s*\d+)*\s*\]')
    result = []
    i = 0
    pending_citations = []
    n = len(text)
    while i < n:
        m = citation_pat.match(text, i)
        if m:
            citation = m.group()
            before = text[:i].rstrip()
            # Already at sentence end? (don't treat "1." or "2." as sentence end)
            is_sentence_end = False
            if before and before[-1] in '!?':
                is_sentence_end = True
            elif before and before[-1] == '.' and not _is_list_number_period(before, len(before) - 1):
                is_sentence_end = True
            if is_sentence_end:
                result.append(citation)
            else:
                pending_citations.append(citation)
            i = m.end()
            if i < n and text[i] == ' ':
                i += 1
            continue
        c = text[i]
        result.append(c)
        # Flush citations at sentence end, but not after list-number period
        if c in '!?':
            for cit in pending_citations:
                result.append(' ')
                result.append(cit)
            pending_citations = []
        elif c == '.' and not _is_list_number_period(text, i):
            for cit in pending_citations:
                result.append(' ')
                result.append(cit)
            pending_citations = []
        i += 1
    for cit in pending_citations:
        result.append(' ')
        result.append(cit)
    return ''.join(result)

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
        stats = await run_in_threadpool(rag.get_index_stats)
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
        result = await run_in_threadpool(
            lambda: rag.query(query_text=request.query, top_k=request.top_k),
        )
        
        # Format response: dedupe citations, then move bracket-style citations to end of sentences
        response_text = move_citations_to_end_of_sentence(result["response"])
        response = {
            "response": response_text,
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
        results = await run_in_threadpool(
            lambda: rag.get_similar_documents(
                query_text=request.query,
                top_k=request.top_k,
            ),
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

class WordDocumentRequest(BaseModel):
    doc_text: str
    doc_title: str

@router.post("/add-cache-document")
async def upload_word_document(request: WordDocumentRequest):
    """
    Endpoint specifically for Word Add-in documents.
    Handles automatic ingestion of Word documents into RAG.
    """
    if not LLAMAINDEX_ENABLED:
        raise HTTPException(status_code=503, detail="LlamaIndex is disabled")

    try:
        from llama_index.core import Document
        import uuid
        from datetime import datetime
        
        # Validate input
        if not request.doc_text or not request.doc_text.strip():
            raise HTTPException(status_code=400, detail="Document text is empty")
        
        if not request.doc_title or not request.doc_title.strip():
            request.doc_title = "Untitled Document"
        
        # Create LlamaIndex Document with comprehensive metadata
        rag = get_rag_instance()
        document = Document(
            text=request.doc_text,
            metadata={
                "filename": request.doc_title,
                "file_type": "word_document",
                "source": "word_addin",
                "upload_timestamp": str(pd.Timestamp.now()),
                "document_length": len(request.doc_text),
                "word_count": len(request.doc_text.split()),
            }
        )
        
        logger.info(f"📄 Adding Word document to RAG: {request.doc_title}")
        # Run in thread pool so event loop stays free for other requests
        result = await run_in_threadpool(rag.add_documents, [document])
        
        # Extract metadata from result
        doc_metadata = {}
        if result and isinstance(result, dict):
            doc_metadata = {
                "file_id": result.get("file_id", request.doc_title),
                "filename": result.get("filename", request.doc_title),
                "chunks_created": result.get("chunks_created", 0),
            }
        else:
            doc_metadata = {
                "filename": request.doc_title,
            }
        
        logger.info(f"✅ Successfully added Word document: {doc_metadata}")
        
        return {
            "success": True,
            "message": f"Document '{request.doc_title}' successfully added to RAG",
            "file_id": doc_metadata.get("file_id"),
            "filename": doc_metadata.get("filename"),
            "metadata": doc_metadata
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Error uploading Word document: {e}", exc_info=True)
        raise HTTPException(
            status_code=500, 
            detail=f"Failed to upload Word document: {str(e)}"
        )

def _ensure_indexing_jobs(request: Request) -> dict:
    """Ensure indexing_jobs dict exists on app state."""
    if not hasattr(request.app.state, "indexing_jobs"):
        request.app.state.indexing_jobs = {}
    return request.app.state.indexing_jobs


async def _run_indexing_background(
    request: Request,
    document,
    file_id: str,
    filename: str,
    job_id: str,
):
    """Run add_documents in thread pool and update job status."""
    jobs = _ensure_indexing_jobs(request)
    try:
        rag = get_rag_instance()
        await run_in_threadpool(rag.add_documents, [document])
        jobs[job_id] = {
            "status": "completed",
            "file_id": file_id,
            "filename": filename,
            "error": None,
        }
        logger.info(f"✅ Background indexing completed: {filename} (job_id={job_id})")
    except Exception as e:
        logger.error(f"❌ Background indexing failed for {filename}: {e}", exc_info=True)
        jobs[job_id] = {
            "status": "failed",
            "file_id": file_id,
            "filename": filename,
            "error": str(e),
        }


def _run_extraction_and_indexing_sync(
    request: Request,
    tmp_path: str,
    file_id: str,
    filename: str,
    content_type: str,
    job_id: str,
) -> None:
    """Sync: extract text from temp file, then index. Run in thread pool."""
    try:
        logger.info(f"[upload] Extraction started: {filename} (job_id={job_id})")
        processed_text = process_document_from_path(tmp_path, filename, content_type)
        if not processed_text:
            raise ValueError("Failed to extract text")
        logger.info(f"[upload] Extraction done: {filename} ({len(processed_text)} chars), building document")
        from llama_index.core import Document
        document = Document(
            text=processed_text,
            metadata={
                "file_id": file_id,
                "filename": filename,
                "file_type": content_type,
                "upload_timestamp": str(pd.Timestamp.now()),
                "source": "llamaindex_upload",
            },
        )
        rag = get_rag_instance()
        logger.info(f"[upload] Indexing started (add_documents): {filename} (job_id={job_id})")
        rag.add_documents([document])
        jobs = _ensure_indexing_jobs(request)
        jobs[job_id] = {
            "status": "completed",
            "file_id": file_id,
            "filename": filename,
            "error": None,
        }
        logger.info(f"[upload] Indexing completed: {filename} (job_id={job_id})")
    except Exception as e:
        logger.error(f"❌ Background extraction/indexing failed for {filename}: {e}", exc_info=True)
        jobs = _ensure_indexing_jobs(request)
        jobs[job_id] = {
            "status": "failed",
            "file_id": file_id,
            "filename": filename,
            "error": str(e),
        }
    finally:
        try:
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)
                logger.info(f"[upload] Temp file removed: {tmp_path}")
        except Exception:
            pass


async def _run_extraction_and_indexing_background(
    request: Request,
    tmp_path: str,
    file_id: str,
    filename: str,
    content_type: str,
    job_id: str,
) -> None:
    """Run extraction + indexing in thread pool so the event loop is not blocked."""
    logger.info(f"[upload] Background task started: {filename} (job_id={job_id})")
    await run_in_threadpool(
        _run_extraction_and_indexing_sync,
        request,
        tmp_path,
        file_id,
        filename,
        content_type or "",
        job_id,
    )


@router.post("/upload-document")
@router.post("/ingest-document")  # Alias; accepts form field "file" or "document"
async def upload_document(
    request: Request,
    file: Optional[UploadFile] = File(None),
    document: Optional[UploadFile] = File(None),
):
    """Upload a document for LlamaIndex. Returns 202 immediately; text extraction and indexing run in background.
    Accepts multipart form with field name 'file' or 'document'."""
    if not LLAMAINDEX_ENABLED:
        raise HTTPException(status_code=503, detail="LlamaIndex is disabled")

    upload = file or document
    if not upload:
        raise HTTPException(
            status_code=422,
            detail="Missing file: send multipart/form-data with a field named 'file' or 'document'",
        )

    try:
        filename = upload.filename or "document"
        logger.info(f"[upload] Reading file from request: {filename}")
        # Save uploaded file to a temp path so we can return 202 without waiting for extraction
        ext = os.path.splitext(filename)[1].lower() or ".bin"
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            contents = await upload.read()
            tmp.write(contents)
            tmp_path = tmp.name
        logger.info(f"[upload] File saved to temp: {tmp_path} ({len(contents)} bytes)")

        file_id = str(uuid.uuid4())
        job_id = str(uuid.uuid4())
        content_type = upload.content_type or ""

        jobs = _ensure_indexing_jobs(request)
        jobs[job_id] = {
            "status": "indexing",
            "file_id": file_id,
            "filename": filename,
            "error": None,
        }

        logger.info(f"[upload] Returning 202 and starting background task: {filename} (job_id={job_id})")
        asyncio.create_task(_run_extraction_and_indexing_background(
            request, tmp_path, file_id, filename, content_type, job_id
        ))

        logger.info(f"[upload] 202 response sent; extraction + indexing running in background: {filename} (job_id={job_id})")

        return JSONResponse(
            status_code=202,
            content={
                "file_id": file_id,
                "filename": filename,
                "job_id": job_id,
                "status": "indexing",
                "message": "Document accepted; poll /llamaindex/indexing-status/{job_id} for completion"
            }
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Error uploading document: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/indexing-status/{job_id}")
async def get_indexing_status(request: Request, job_id: str):
    """Return status of a background indexing job."""
    jobs = _ensure_indexing_jobs(request)
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    return jobs[job_id]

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
                    
                    # Add to RAG index (thread pool to avoid blocking other requests)
                    await run_in_threadpool(rag.add_documents, [document])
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
        
        # Persist the index after all uploads (thread pool)
        await run_in_threadpool(rag.index.storage_context.persist)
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
        await run_in_threadpool(rag.delete_documents, [document_id])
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
        # Resolve and fetch in thread pool so upload + chat can run concurrently
        doc_ids = await run_in_threadpool(
            rag.resolve_file_ids_to_doc_ids,
            request_body.file_ids,
            True,
        )
        if not doc_ids:
            raise HTTPException(
                status_code=404,
                detail="None of the given file_ids are indexed in LlamaIndex; upload and index documents first."
            )
        resp = await run_in_threadpool(
            rag.get_top_k_chunks,
            request_body.query,
            doc_ids,
        )

        if not resp: 
            raise HTTPException(status_code=404, detail="Top-k chunks cannot be retrieved")

        result = []

        for doc_id, data in resp.get('per_document_metadata', {}).items():
            doc_name = decode_html_apostrophe(data.get('filename') or '')
            chunks = [decode_html_apostrophe(t) for t in (data.get('texts') or [])]
            doc_entry = {
                "document_name": doc_name,
                "chunks": chunks,
            }
            link = data.get("url") or data.get("link")
            if link:
                doc_entry["link"] = link
            result.append(doc_entry)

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
        logger.info(f"Calling for chunks for the following file_ids {file_ids}")
        rag = get_rag_instance()
        # Resolve and fetch in thread pool so upload + chat can run concurrently
        doc_ids = await run_in_threadpool(
            rag.resolve_file_ids_to_doc_ids,
            file_ids,
            True,
        )
        if not doc_ids:
            raise HTTPException(
                status_code=404,
                detail="None of the given file_ids are indexed in LlamaIndex."
            )
        resp = await run_in_threadpool(rag.get_document_by_doc_id, doc_ids)

        if not resp:
            raise HTTPException(status_code=404, detail="Documents chunks cannot be retrieved")

        # Decode &#39; in titles and chunk text; pass through link when present
        decoded = []
        for item in resp:
            entry = {
                "document_name": decode_html_apostrophe(item.get("document_name", "")),
                "chunks": [decode_html_apostrophe(c) for c in item.get("chunks", [])],
            }
            if item.get("link"):
                entry["link"] = item["link"]
            decoded.append(entry)
        return decoded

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
        ok = await run_in_threadpool(rag.delete_by_filename, filename)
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
        stats = await run_in_threadpool(rag.get_index_stats)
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
    model: Optional[str] = DEFAULT_MODEL
    domain_use_case: Optional[str] = "general"
    # regeneration: Boolean = false

class UnifiedChatResponse(BaseModel):
    intent: str
    confidence: float

class IntentClassificationRequest(BaseModel):
    user_message: str
    model: Optional[str] = DEFAULT_MODEL

async def classify_intent(
    user_message: str,
    model: str = None
) -> Dict[str, str]:
    if model is None:
        model = DEFAULT_MODEL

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
        return {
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

        document_chunks = []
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
            doc_name = obj.get('document_name', '')
            link = obj.get('link')
            header = f"The following chunks are from the document: {doc_name}"
            if link:
                header += f" | Link: {link}"
            header += "\n"
            paragraph = header
            for txt in obj.get('chunks', []):
                paragraph += txt + '\n'
            doc_texts.append(paragraph)

        relevant_chunks += '\n\n--- END OF DOCUMENT ---\n\n'.join(doc_texts)

        return {
            "chunks": relevant_chunks,
            "type": intent,
            "sources": [
                {"document_name": obj.get("document_name"), "link": obj.get("link")}
                for obj in document_chunks
            ]
        }

    except Exception as e:
        logger.error(f"❌ Unified chat endpoint failed: {e}")
        raise HTTPException(status_code=500, detail=f"Unified chat failed: {e}")



