from fastapi import FastAPI, HTTPException, Request, Query, Body
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from typing import List, Optional
import os
import uvicorn
from datetime import datetime, timezone
import logging
import sys
from contextlib import asynccontextmanager
import threading
from queue import Queue
from pathlib import Path

# Add backend directory to path for local development
backend_dir = Path(__file__).parent.parent.parent
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

# Import shared configuration and logging
from shared.config.logger import get_logger, configure_logging
from shared.config.env_config import ENVIRONMENT

# Import shared models
from shared.models.chat import (
    ChatRequest,
    DocumentContextRequest,
    MessagePreparationRequest,
    ContextAssemblyRequest,
    OoxmlTrackedChangesRequest,
)

# Import shared utilities
from shared.utils.vertexai_helper import chat_vertexai, chat_vertexai_stream

# Import chat service modules
from .document_processor import DocumentProcessor
from .message_preparer import MessagePreparer
from .ooxml_tracked_changes import extract_tracked_change_versions
from .token_manager import TokenManager
from .context_assembler import ContextAssembler
from .user_preferences import get_user_domain_preference

# Configure logging
configure_logging()
logger = get_logger(__name__)

# Global state for services
services_state = {
    "startup_complete": False,
    "vertexai_available": False
}

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager for startup and shutdown"""
    # Startup
    logger.info("Starting Chat Service...")
    logger.info(f"Environment detected: {ENVIRONMENT}")
    
    try:
        # Check VertexAI availability
        try:
            from shared.utils.vertexai_helper import chat_vertexai
            services_state["vertexai_available"] = True
            logger.info("VertexAI helper module loaded successfully")
        except Exception as e:
            services_state["vertexai_available"] = False
            logger.warning(f"VertexAI helper module not available: {e}")
        
        # Only mark startup complete AFTER all initialization is done
        services_state["startup_complete"] = True
        logger.info("Chat Service startup completed successfully")
        
    except Exception as e:
        logger.error(f"Chat Service startup failed: {e}")
        services_state["startup_complete"] = False
    
    yield
    
    # Shutdown
    logger.info("Shutting down Chat Service...")
    try:
        logger.info("Shutdown completed successfully")
    except Exception as e:
        logger.error(f"Error during shutdown: {e}")

# Initialize FastAPI with lifespan
app = FastAPI(
    title="Chat Service API",
    description="Chat Service for Lexie",
    version="1.0.0",
    lifespan=lifespan
)

# CORS configuration
def get_cors_origins():
    """Get CORS origins with fallback handling"""
    try:
        raw_origins = os.getenv(
            "ALLOWED_ORIGINS",
            ",".join([
                "https://localhost:3000",
                "https://localhost:3001",
                "https://127.0.0.1:3000",
                "https://127.0.0.1:3001",
                "http://localhost:3000",
                "http://localhost:3001",
                "http://127.0.0.1:3000",
                "http://127.0.0.1:3001",
                "https://www.getanalyst.today",
                "https://getanalyst.today",
            ])
        )
        return [o.strip() for o in raw_origins.split(",") if o.strip()]
    except Exception as e:
        logger.error(f"Error parsing CORS origins: {e}")
        return ["https://localhost:3000", "http://localhost:3000"]

def get_cors_regex():
    """Get CORS regex pattern with fallback"""
    try:
        return os.getenv(
            "ALLOWED_ORIGIN_REGEX",
            r"https://.*\.officeapps\.live\.com"
            r"|https://.*\.sharepoint\.com"
            r"|https://.*\.azurewebsites\.net"
            r"|https://.*\.azurestaticapps\.net"
        )
    except Exception as e:
        logger.error(f"Error parsing CORS regex: {e}")
        return r"https://.*\.officeapps\.live\.com|https://.*\.sharepoint\.com"

# Health check endpoint
@app.get("/api/health")
async def health_check():
    """Comprehensive health check endpoint"""
    try:
        health_status = {
            "status": "healthy" if services_state["startup_complete"] else "degraded",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "service": "chat",
            "services": {
                "vertexai_available": services_state["vertexai_available"],
                "startup_complete": services_state["startup_complete"]
            },
            "environment": ENVIRONMENT,
        }
        
        # Determine overall status
        if not services_state["startup_complete"]:
            health_status["status"] = "degraded"
        elif not services_state["vertexai_available"]:
            health_status["status"] = "degraded"
        
        return health_status
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return JSONResponse(
            status_code=500,
            content={"status": "unhealthy", "error": str(e)}
        )

# Root endpoint
@app.get("/")
async def root():
    """Root endpoint with basic app information"""
    return JSONResponse(content={
        "status": "ok",
        "message": "Chat Service API is running",
        "version": "1.0.0",
        "environment": ENVIRONMENT,
        "timestamp": datetime.now(timezone.utc).isoformat()
    })

# Service availability check middleware
async def check_service_availability(request: Request, call_next):
    """Middleware to check if required services are available"""
    # Skip health checks and root endpoint
    if request.url.path in ["/", "/api/health", "/api/test-cors"]:
        return await call_next(request)
    
    # Check if startup is complete
    if not services_state["startup_complete"]:
        return JSONResponse(
            status_code=503,
            content={"error": "Service is starting up, please try again in a moment"}
        )
    
    response = await call_next(request)
    return response

# Add middleware
app.middleware("http")(check_service_availability)

# Apply CORS middleware LAST so it wraps everything else.
# In FastAPI, middleware is executed in the order of addition for the request, but in REVERSE order for the response.
# However, for early returns from middleware, adding CORS middleware last ensures it intercepts the response.
try:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=get_cors_origins(),
        allow_origin_regex=get_cors_regex(),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["Content-Disposition", "Content-Type"],
    )
    logger.info("CORS middleware configured last successfully")
except Exception as e:
    logger.error(f"Failed to configure CORS middleware: {e}")

# Streaming JSON generator helper
def generate_streaming_json(stream_generator):
    """
    Generator function that yields NDJSON strings from a stream of dictionaries.
    Each yielded item is a UTF-8 encoded bytestring representing a single JSON object,
    terminated by a newline character.
    """
    import json
    
    def sanitize_data_for_json(data):
        """Recursively sanitize data for JSON serialization"""
        if isinstance(data, dict):
            return {k: sanitize_data_for_json(v) for k, v in data.items()}
        elif isinstance(data, list):
            return [sanitize_data_for_json(item) for item in data]
        elif isinstance(data, str):
            # Remove control characters except newlines and tabs
            return ''.join(char for char in data if ord(char) >= 32 or char in '\n\t')
        else:
            return data
    
    chunks_processed = 0
    chunks_yielded = 0
        
    try:
        for chunk_dict in stream_generator:
            chunks_processed += 1
            try:
                # Sanitize all string values in the dictionary before serialization
                sanitized_chunk = sanitize_data_for_json(chunk_dict)
                
                # Ensure 'done' field is a boolean
                if 'done' in sanitized_chunk and not isinstance(sanitized_chunk['done'], bool):
                    sanitized_chunk['done'] = bool(sanitized_chunk.get('done'))

                json_chunk_str = json.dumps(sanitized_chunk, ensure_ascii=False) + "\n"
                
                # Yield as bytes
                yield json_chunk_str.encode('utf-8')
                chunks_yielded += 1

            except (TypeError, ValueError) as e:
                logger.error(f"Failed to serialize chunk to JSON: {e}")
                logger.error(f"Problematic chunk data: {chunk_dict}")
                # Yield an error chunk to the client
                # Use 'content' to match the standard format from vertexai_helper.py
                error_payload = {
                    "type": "error",
                    "content": f"JSON serialization error: {e}",
                    "done": True
                }
                yield (json.dumps(error_payload) + "\n").encode('utf-8')
                break  # Stop processing after a serialization error
    
    except Exception as e:
        logger.error(f"Error in streaming generator: {e}", exc_info=True)
        # Yield a final error message to the client
        # Use 'content' to match the standard format from vertexai_helper.py
        error_payload = {
            "type": "error",
            "content": f"Streaming error: {e}",
            "done": True
        }
        yield (json.dumps(error_payload) + "\n").encode('utf-8')

# Document processing endpoint
@app.post("/chat/process-document")
async def process_document(request: DocumentContextRequest):
    """
    Process raw document content from frontend
    Applies structure tagging and sanitization
    
    Business logic: Decides whether to use selection or full document content
    (selection takes priority if it has non-empty text)
    """
    try:
        has_tracked = bool(request.raw_content_cleaned and request.raw_content_accepted)
        logger.info("Processing document content", {
            "document_id": request.document_id,
            "content_length": len(request.raw_content) if request.raw_content else 0,
            "has_structure": request.structure is not None,
            "title": request.title,
            "has_tracked_changes": has_tracked,
        })
        
        # Chat context: do not tag (plain text only). Editor adds tags in its own flow.
        options = {**(request.options or {}), "skipStructureTagging": True}
        result = DocumentProcessor.process_document_content(
            raw_content=request.raw_content,
            structure=request.structure,
            title=request.title,
            options=options,
            raw_content_cleaned=request.raw_content_cleaned,
            raw_content_accepted=request.raw_content_accepted,
        )
        
        if result.get("has_tracked_changes"):
            logger.info("process_document_endpoint: response=tracked_changes", {
                "cleaned_length": len(result.get("content_cleaned", "")),
                "accepted_length": len(result.get("content_accepted", "")),
            })
            return {
                "content_cleaned": result["content_cleaned"],
                "content_accepted": result["content_accepted"],
                "title": result["title"],
                "processed": result["processed"],
                "has_tracked_changes": True,
            }
        logger.info("process_document_endpoint: response=single", {"content_length": len(result.get("content", ""))})
        return {
            "content": result["content"],
            "title": result["title"],
            "processed": result["processed"],
            "original_length": result.get("original_length", 0),
            "processed_length": result.get("processed_length", 0),
        }
    except Exception as e:
        logger.error(f"Document processing failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Document processing failed: {e}")


# Extract cleaned/accepted text from Word body OOXML (tracked changes) — chat only
@app.post("/chat/extract-tracked-change-versions")
async def extract_tracked_change_versions_endpoint(request: OoxmlTrackedChangesRequest):
    """
    Parse Word body OOXML and return original (reject all) and modified (accept all) text.
    Frontend calls this when the document has tracked changes, then sends both strings
    to process-document as raw_content_cleaned and raw_content_accepted.
    """
    try:
        ooxml = (request.ooxml or "").strip()
        logger.info("extract_tracked_change_versions_endpoint: stage=request", {"ooxml_length": len(ooxml), "ooxml_empty": not ooxml})
        if not ooxml:
            logger.warning("extract_tracked_change_versions_endpoint: stage=skipped reason=missing_ooxml")
            return {
                "cleaned_text": "",
                "accepted_text": "",
                "has_revisions": False,
                "error": "Missing ooxml"
            }
        cleaned_text, accepted_text, has_revisions = extract_tracked_change_versions(ooxml)
        if cleaned_text is None:
            logger.warning("extract_tracked_change_versions_endpoint: stage=parse_failed reason=extract_returned_none")
            return {
                "cleaned_text": "",
                "accepted_text": "",
                "has_revisions": False,
                "error": "Failed to parse OOXML"
            }
        logger.info("extract_tracked_change_versions_endpoint: stage=done", {
            "has_revisions": has_revisions,
            "cleaned_length": len(cleaned_text or ""),
            "accepted_length": len(accepted_text or ""),
        })
        return {
            "cleaned_text": cleaned_text or "",
            "accepted_text": accepted_text or "",
            "has_revisions": has_revisions,
        }
    except Exception as e:
        logger.error("extract_tracked_change_versions_endpoint: stage=error", exc_info=True, extra={"error": str(e), "error_type": type(e).__name__})
        raise HTTPException(status_code=500, detail=f"Extract tracked change versions failed: {e}")


# Message preparation endpoint
@app.post("/chat/prepare-messages")
async def prepare_messages(request: MessagePreparationRequest):
    """
    Prepare messages for AI API call
    Handles message assembly, filtering, and token truncation
    """
    try:
        logger.info("Preparing messages for AI", {
            "conversation_count": len(request.conversation_messages),
            "has_document": request.document_content is not None,
            "has_tracked_changes": bool(request.document_cleaned and request.document_accepted),
            "context_count": len(request.context_messages) if request.context_messages else 0,
            "max_tokens": request.max_tokens
        })
        
        prepared_messages = MessagePreparer.prepare_messages_for_ai(
            conversation_messages=request.conversation_messages,
            document_content=request.document_content,
            document_title=request.document_title,
            context_messages=request.context_messages,
            max_tokens=request.max_tokens,
            document_cleaned=request.document_cleaned,
            document_accepted=request.document_accepted,
        )
        
        return {
            "messages": prepared_messages,
            "token_count": TokenManager.count_message_tokens(prepared_messages),
            "original_count": len(request.conversation_messages),
            "prepared_count": len(prepared_messages)
        }
    except Exception as e:
        logger.error(f"Message preparation failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Message preparation failed: {e}")


# Context assembly endpoint
@app.post("/chat/assemble-context")
async def assemble_context(request: ContextAssemblyRequest):
    """
    Assemble document context from RAG and ADI documents
    """
    try:
        logger.info("Assembling document context", {
            "doc_count": len(request.doc_ids),
            "has_user_message": request.user_message is not None
        })
        
        assembler = ContextAssembler()
        result = await assembler.assemble_document_context(
            doc_ids=request.doc_ids,
            doc_types=request.doc_types,
            user_message=request.user_message
        )
        
        return result
    except Exception as e:
        logger.error(f"Context assembly failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Context assembly failed: {e}")


# Chat endpoint
@app.post("/chat-lexie")
async def chat_lexie(request: ChatRequest, stream: bool = Query(None, description="Enable/disable streaming responses (default: True)")):
    """
    Chat with Lexie AI
    Now handles document content, message preparation, and domain preference server-side
    """
    if not services_state["vertexai_available"]:
        raise HTTPException(status_code=503, detail="Lexie service unavailable")
    
    try:
        use_streaming = stream if stream is not None else True
        
        # Get domain preference server-side if user_id is provided
        domain_use_case = request.domain_use_case
        if request.user_id:
            try:
                domain_use_case = await get_user_domain_preference(request.user_id)
                logger.debug(f"Fetched domain preference for user {request.user_id}: {domain_use_case}")
            except Exception as e:
                logger.warning(f"Failed to fetch domain preference, using provided: {e}")
                # Use provided domain_use_case as fallback
        
        logger.info(f"Chat request - model: {request.model}, domain: {domain_use_case}, stream: {use_streaming}")
        logger.debug("Chat request details", {
            "message_count": len(request.messages),
            "has_document_content": bool(request.document_content),
            "document_content_length": len(request.document_content) if request.document_content else 0,
            "has_tracked_changes": bool(request.document_cleaned and request.document_accepted),
            "document_title": request.document_title,
            "has_shortcut_prompt": bool(request.shortcut_prompt),
            "has_user_message_text": bool(request.user_message_text),
            "has_prompt_content_for_ai": bool(request.prompt_content_for_ai),
            "has_conversation_context": bool(request.conversation_context)
        })
        
        # Log document content preview for debugging
        if request.document_content:
            preview = request.document_content[:200] if len(request.document_content) > 200 else request.document_content
            logger.debug(f"Document content preview: {preview}...")
        
        # Prepare messages server-side
        # Convert ChatMessage objects to dicts for message preparer
        # Include all message metadata (isGreeting, doNotCache, etc.) for backend filtering
        conversation_messages = [
            {
                "role": msg.role,
                "content": msg.content,
                "isGreeting": msg.isGreeting,  # Pydantic model will use default False if not provided
                "doNotCache": msg.doNotCache   # Pydantic model will use default False if not provided
            }
            for msg in request.messages
        ]
        
        # Prepare messages with document content, context, and prompt combination
        prepared_messages = MessagePreparer.prepare_messages_for_ai(
            conversation_messages=conversation_messages,
            document_content=request.document_content,
            document_title=request.document_title,
            context_messages=request.conversation_context.get("context_messages") if request.conversation_context else None,
            shortcut_prompt=request.shortcut_prompt,
            user_message_text=request.user_message_text,
            prompt_content_for_ai=request.prompt_content_for_ai,
            max_tokens=100000,
            document_cleaned=request.document_cleaned,
            document_accepted=request.document_accepted,
        )
        
        # Format for Vertex AI
        formatted_contents = []
        for msg in prepared_messages:
            role = msg.get('role', 'user')
            content = msg.get('content', '')
            formatted_contents.append({
                'role': role,
                'parts': [{'text': content}]
            })
            
        if use_streaming:
            # When the client disconnects (e.g. user clicks stop), stop pulling from Vertex to save tokens
            cancelled = threading.Event()
            q = Queue()

            def stream_to_queue():
                try:
                    stream_generator = chat_vertexai_stream(formatted_contents, request.model, domain_use_case)
                    for chunk in stream_generator:
                        if cancelled.is_set():
                            logger.info("Chat stream cancelled (client disconnected), stopping Vertex consumption")
                            break
                        q.put(chunk)
                finally:
                    q.put(None)

            thread = threading.Thread(target=stream_to_queue)
            thread.start()

            def read_from_queue():
                try:
                    while True:
                        chunk = q.get()
                        if chunk is None:
                            break
                        yield chunk
                finally:
                    cancelled.set()

            return StreamingResponse(
                generate_streaming_json(read_from_queue()),
                media_type="application/x-ndjson"
            )
        else:
            # Non-streaming for backward compatibility
            result = chat_vertexai(formatted_contents, request.model, domain_use_case)
            logger.info("Chat response generated successfully")
            return {"response": result}

    except Exception as e:
        logger.error(f"Chat generation failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Chat generation failed: {e}")

# Fallback OPTIONS handler for CORS preflight
@app.options("/{full_path:path}")
async def options_catch_all(full_path: str, request: Request):
    """Handle CORS preflight requests"""
    logger.debug(f"OPTIONS request for: {full_path}")
    return {"ok": True}

# Error handlers
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Global exception handler for unhandled errors"""
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "detail": str(exc) if ENVIRONMENT == "development" else "An unexpected error occurred"
        }
    )

@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    """Handle HTTP exceptions"""
    logger.warning(f"HTTP exception: {exc.status_code} - {exc.detail}")
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": exc.detail}
    )

if __name__ == "__main__":
    try:
        port = int(os.getenv("PORT", "8001"))
        logger.info(f"Starting Chat Service on port {port}...")
        uvicorn.run("main:app", host="0.0.0.0", port=port, reload=False)
    except Exception as e:
        logger.error(f"Failed to start server: {e}")
        sys.exit(1)

