from fastapi import FastAPI, HTTPException, Request, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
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
from shared.models.edit import EditRequest, PromptRefinementRequest, MarkdownProcessRequest

# Import shared utilities
from shared.utils.vertexai_helper import edit_vertexai, edit_vertexai_stream, refine_prompt_vertexai
from shared.utils.markdown_processor import process_ai_output, detect_markdown

# Configure logging
configure_logging()
logger = get_logger(__name__)

# Global state for services
services_state = {
    "startup_complete": False,
    "vertexai_available": False,
    "markdown_available": False
}

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager for startup and shutdown"""
    # Startup
    logger.info("Starting Edit Service...")
    logger.info(f"Environment detected: {ENVIRONMENT}")
    
    try:
        # Check VertexAI availability
        try:
            from shared.utils.vertexai_helper import edit_vertexai
            services_state["vertexai_available"] = True
            logger.info("VertexAI helper module loaded successfully")
        except Exception as e:
            services_state["vertexai_available"] = False
            logger.warning(f"VertexAI helper module not available: {e}")
        
        # Check Markdown processor availability
        try:
            from shared.utils.markdown_processor import process_ai_output
            services_state["markdown_available"] = True
            logger.info("Markdown processor module loaded successfully")
        except Exception as e:
            services_state["markdown_available"] = False
            logger.warning(f"Markdown processor module not available: {e}")
        
        # Only mark startup complete AFTER all initialization is done
        services_state["startup_complete"] = True
        logger.info("Edit Service startup completed successfully")
        
    except Exception as e:
        logger.error(f"Edit Service startup failed: {e}")
        services_state["startup_complete"] = False
    
    yield
    
    # Shutdown
    logger.info("Shutting down Edit Service...")
    try:
        logger.info("Shutdown completed successfully")
    except Exception as e:
        logger.error(f"Error during shutdown: {e}")

# Initialize FastAPI with lifespan
app = FastAPI(
    title="Edit Service API",
    description="Edit Service for Lexie",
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
            "service": "edit",
            "services": {
                "vertexai_available": services_state["vertexai_available"],
                "markdown_available": services_state["markdown_available"],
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
        "message": "Edit Service API is running",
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

# Edit endpoint
@app.post("/edit-lexie")
async def edit_lexie(request: EditRequest, stream: bool = Query(None, description="Enable/disable streaming responses (default: True)")):
    """
    Edit text with Lexie AI
    """
    if not services_state["vertexai_available"]:
        raise HTTPException(status_code=503, detail="Lexie service unavailable")
    
    try:
        use_streaming = stream if stream is not None else True
        logger.info(f"Edit request - model: {request.model}, domain: {request.domain_use_case}, stream: {use_streaming}")
        
        if use_streaming:
            # When the client disconnects (e.g. user clicks stop), stop pulling from Vertex to save tokens
            cancelled = threading.Event()
            q = Queue()

            def stream_to_queue():
                try:
                    stream_generator = edit_vertexai_stream(request.prompt, model=request.model, domain_use_case=request.domain_use_case)
                    for chunk in stream_generator:
                        if cancelled.is_set():
                            logger.info("Edit stream cancelled (client disconnected), stopping Vertex consumption")
                            break
                        q.put(chunk)
                finally:
                    q.put(None)

            thread = threading.Thread(target=stream_to_queue)
            thread.start()

            def markdown_processing_wrapper(dict_stream_gen):
                for chunk_data in dict_stream_gen:
                    if chunk_data and chunk_data.get('type') == 'done':
                        final_text = chunk_data.get('content') or chunk_data.get('response', '')
                        if final_text and services_state["markdown_available"] and detect_markdown(final_text):
                            logger.info("Processing markdown in final streaming chunk")
                            processed_text = process_ai_output(final_text, "text")
                            chunk_data['content'] = processed_text
                            chunk_data['response'] = processed_text
                        yield chunk_data
                    elif chunk_data:
                        yield chunk_data

            def read_from_queue():
                def queue_reader_gen():
                    try:
                        while True:
                            chunk = q.get()
                            if chunk is None:
                                break
                            yield chunk
                    finally:
                        cancelled.set()

                processed_stream = markdown_processing_wrapper(queue_reader_gen())
                yield from processed_stream

            return StreamingResponse(
                generate_streaming_json(read_from_queue()),
                media_type="application/x-ndjson"
            )
        else:
            # Non-streaming for backward compatibility
            result = edit_vertexai(request.prompt, model=request.model, domain_use_case=request.domain_use_case)
            
            if result and services_state["markdown_available"] and detect_markdown(result):
                logger.info("Processing markdown in AI output")
                processed_result = process_ai_output(result, "text")
                return {"response": processed_result}
            else:
                return {"response": result}

    except Exception as e:
        logger.error(f"Edit generation failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Edit generation failed: {e}")

# Refine prompt endpoint
@app.post("/refine-prompt")
async def refine_prompt(request: PromptRefinementRequest):
    """
    Refine a user prompt using Vertex AI with Gemini 2.5 Pro at 0.7 temperature.
    """
    try:
        logger.info(f"Backend: refine-prompt endpoint received. Original prompt (first 200 chars): {request.prompt[:200]}...")
        
        # Use the prompt refinement function with Gemini 2.5 Pro
        result = refine_prompt_vertexai(request.prompt, model="gemini-2.5-pro")
        logger.info(f"Backend: Prompt refinement successful. Result length: {len(result)}")
        return {"refined_prompt": result}
    except Exception as e:
        logger.error(f"Prompt refinement failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Prompt refinement failed: {e}")

# Process markdown endpoint
@app.post("/process-markdown")
async def process_markdown(request: MarkdownProcessRequest):
    """Process markdown text"""
    if not services_state["markdown_available"]:
        raise HTTPException(status_code=503, detail="Markdown processing service unavailable")
    
    try:
        if not request.text:
            raise HTTPException(status_code=400, detail="No text provided")
        
        result = process_ai_output(request.text, request.output_format)
        return {"response": result, "format": request.output_format}

    except Exception as e:
        logger.error(f"Markdown processing failed: {e}")
        raise HTTPException(status_code=500, detail=f"Markdown processing failed: {e}")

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
        port = int(os.getenv("PORT", "8002"))
        logger.info(f"Starting Edit Service on port {port}...")
        uvicorn.run("main:app", host="0.0.0.0", port=port, reload=False)
    except Exception as e:
        logger.error(f"Failed to start server: {e}")
        sys.exit(1)

