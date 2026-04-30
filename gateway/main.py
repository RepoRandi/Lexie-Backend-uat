from fastapi import FastAPI, HTTPException, Request, Query, Depends, APIRouter
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse, Response
import os
import uvicorn
from datetime import datetime, timezone
import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path
import asyncio
import httpx
from typing import Optional
from urllib.parse import urlparse 

# Add backend directory to path for local developments
backend_dir = Path(__file__).parent.parent
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

# Import shared configuration and logging
from shared.config.logger import get_logger, configure_logging
from shared.config.env_config import ENVIRONMENT

# Configure logging
configure_logging()
logger = get_logger(__name__)

# Service URLs - can be overridden by environment variables
SERVICE_URLS = {
    "chat": os.getenv("CHAT_SERVICE_URL", "http://localhost:8001"),
    "edit": os.getenv("EDIT_SERVICE_URL", "http://localhost:8002"),
    "text_calculation": os.getenv("TEXT_CALCULATION_SERVICE_URL", "http://localhost:8003"),
    "document_processing": os.getenv("DOCUMENT_PROCESSING_SERVICE_URL", "http://localhost:8004"),
    "rag": os.getenv("RAG_SERVICE_URL", "http://localhost:8005"),
    "ipos": os.getenv("IPOS_SERVICE_URL", "http://localhost:8006"),
}

# Global state for services
services_state = {
    "startup_complete": False,
    "service_health": {}
}

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager for startup and shutdown"""
    # Startup
    logger.info("Starting API Gateway...")
    logger.info(f"Environment detected: {ENVIRONMENT}")
    
    try:
        # Check service availability
        async with httpx.AsyncClient(timeout=5.0) as client:
            for service_name, service_url in SERVICE_URLS.items():
                try:
                    health_url = f"{service_url}/api/health"
                    response = await client.get(health_url)
                    if response.status_code == 200:
                        services_state["service_health"][service_name] = True
                        logger.info(f"✅ {service_name} service is available at {service_url}")
                    else:
                        services_state["service_health"][service_name] = False
                        logger.warning(f"⚠️ {service_name} service returned status {response.status_code}")
                except Exception as e:
                    services_state["service_health"][service_name] = False
                    logger.warning(f"⚠️ {service_name} service at {service_url} is not available: {e}")
        
        # Only mark startup complete AFTER all initialization is done
        services_state["startup_complete"] = True
        logger.info("API Gateway startup completed successfully")
        
    except Exception as e:
        logger.error(f"API Gateway startup failed: {e}")
        services_state["startup_complete"] = False
    
    yield
    
    # Shutdown
    logger.info("Shutting down API Gateway...")
    try:
        logger.info("Shutdown completed successfully")
    except Exception as e:
        logger.error(f"Error during shutdown: {e}")

# Initialize FastAPI with lifespan
app = FastAPI(
    title="Lexie API Gateway",
    description="API Gateway for Lexie Microservices",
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
        # Check all services
        service_statuses = {}
        async with httpx.AsyncClient(timeout=5.0) as client:
            for service_name, service_url in SERVICE_URLS.items():
                try:
                    health_url = f"{service_url}/api/health"
                    response = await client.get(health_url)
                    service_statuses[service_name] = {
                        "available": response.status_code == 200,
                        "url": service_url
                    }
                except Exception as e:
                    service_statuses[service_name] = {
                        "available": False,
                        "url": service_url,
                        "error": str(e)
                    }
        
        all_healthy = all(status.get("available", False) for status in service_statuses.values())
        
        health_status = {
            "status": "healthy" if all_healthy else "degraded",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "service": "gateway",
            "services": service_statuses,
            "environment": ENVIRONMENT,
        }
        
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
        "message": "Lexie API Gateway is running",
        "version": "1.0.0",
        "environment": ENVIRONMENT,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "services": list(SERVICE_URLS.keys())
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
            content={"error": "Gateway is starting up, please try again in a moment"}
        )
    
    response = await call_next(request)
    return response

# Add middleware
app.middleware("http")(check_service_availability)

# Apply CORS middleware LAST so it wraps everything else, including service availability and exception handlers.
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

# Proxy function
async def proxy_request(
    service_name: str,
    path: str,
    method: str,
    request: Request,
    include_query: bool = True
):
    """Proxy request to a microservice"""
    if service_name not in SERVICE_URLS:
        raise HTTPException(status_code=404, detail=f"Service {service_name} not found")
    
    service_url = SERVICE_URLS[service_name]
    target_url = f"{service_url}{path}"
    
    if include_query and request.url.query:
        target_url += f"?{request.url.query}"
    
    # Get headers (exclude host and connection)
    headers = dict(request.headers)
    headers.pop("host", None)
    headers.pop("connection", None)
    
    # Check if this is a file upload (multipart/form-data)
    content_type = headers.get("content-type", "")
    is_multipart = "multipart/form-data" in content_type
    
    try:
        async with httpx.AsyncClient(timeout=300.0) as client:
            if is_multipart:
                # Handle file uploads
                form_data = await request.form()
                files = []
                data = {}
                
                for key, value in form_data.items():
                    if hasattr(value, "read"):  # It's a file
                        file_content = await value.read()
                        files.append((key, (value.filename, file_content, value.content_type)))
                    else:
                        data[key] = value
                
                response = await client.request(
                    method=method,
                    url=target_url,
                    files=files if files else None,
                    data=data if data else None,
                    headers={k: v for k, v in headers.items() if k.lower() != "content-type"},
                    follow_redirects=True
                )
            else:
                # Get request body if present
                body = None
                if method in ["POST", "PUT", "PATCH"]:
                    try:
                        body = await request.body()
                    except Exception:
                        pass
                
                response = await client.request(
                    method=method,
                    url=target_url,
                    content=body,
                    headers=headers,
                    follow_redirects=True
                )
            
            # Handle streaming responses
            if response.headers.get("content-type", "").startswith("application/x-ndjson"):
                async def stream_response():
                    async for chunk in response.aiter_bytes():
                        yield chunk
                
                return StreamingResponse(
                    stream_response(),
                    status_code=response.status_code,
                    media_type=response.headers.get("content-type", "application/x-ndjson"),
                    headers={k: v for k, v in response.headers.items() if k.lower() not in ["content-length", "transfer-encoding"]}
                )
            
            # Regular response
            content_type_header = response.headers.get("content-type", "")
            if content_type_header.startswith("application/json"):
                return JSONResponse(
                    content=response.json(),
                    status_code=response.status_code,
                    headers={k: v for k, v in response.headers.items() if k.lower() not in ["content-length", "transfer-encoding"]}
                )
            else:
                # Return raw response for non-JSON content
                return Response(
                    content=response.content,
                    status_code=response.status_code,
                    media_type=content_type_header,
                    headers={k: v for k, v in response.headers.items() if k.lower() not in ["content-length", "transfer-encoding"]}
                )
    except httpx.TimeoutException:
        logger.error(f"Timeout when proxying to {service_name} at {target_url}")
        raise HTTPException(status_code=504, detail=f"Service {service_name} timeout")
    except httpx.ConnectError:
        logger.error(f"Connection error when proxying to {service_name} at {target_url}")
        raise HTTPException(status_code=503, detail=f"Service {service_name} unavailable")
    except Exception as e:
        logger.error(f"Error proxying to {service_name}: {e}")
        raise HTTPException(status_code=500, detail=f"Error proxying to {service_name}: {str(e)}")

# --- API Protection (MSAL JWT) ---
async def verify_msal_token(request: Request):
    """Enforce that MSAL access tokens are present on backend API calls."""
    # Allow internal network calls or dev bypass if necessary, but by default enforce
    auth_header = request.headers.get("Authorization")
    if not auth_header or not auth_header.startswith("Bearer "):
        logger.warning(f"Unauthorized access attempt to {request.url.path}")
        raise HTTPException(status_code=401, detail="Unauthorized: Missing MSAL login token. Please sign in.")
    # Extract the token (can be expanded for full JWKS verification via fastapi-azure-auth)
    token = auth_header.split(" ")[1]
    if len(token) < 20:
        raise HTTPException(status_code=401, detail="Unauthorized: Invalid MSAL token format.")

# Create a router for all proxy endpoints that requires the MSAL token
proxy_router = APIRouter(dependencies=[Depends(verify_msal_token)])

# Route definitions - Chat Service
@proxy_router.post("/chat-lexie")
@proxy_router.get("/chat-lexie")
async def chat_lexie_proxy(request: Request):
    """Proxy to chat service"""
    return await proxy_request("chat", "/chat-lexie", request.method, request)

@proxy_router.post("/chat/extract-tracked-change-versions")
async def chat_extract_tracked_change_versions_proxy(request: Request):
    """Proxy to chat service for OOXML tracked-changes extraction (chat only)"""
    return await proxy_request("chat", "/chat/extract-tracked-change-versions", request.method, request)

@proxy_router.post("/chat/process-document")
@proxy_router.get("/chat/process-document")
async def chat_process_document_proxy(request: Request):
    """Proxy to chat service document processing"""
    return await proxy_request("chat", "/chat/process-document", request.method, request)

@proxy_router.post("/chat/prepare-messages")
@proxy_router.get("/chat/prepare-messages")
async def chat_prepare_messages_proxy(request: Request):
    """Proxy to chat service message preparation"""
    return await proxy_request("chat", "/chat/prepare-messages", request.method, request)

@proxy_router.post("/chat/assemble-context")
@proxy_router.get("/chat/assemble-context")
async def chat_assemble_context_proxy(request: Request):
    """Proxy to chat service context assembly"""
    return await proxy_request("chat", "/chat/assemble-context", request.method, request)

@proxy_router.post("/chat/generate-title")
async def chat_generate_title_proxy(request: Request):
    """Proxy to chat service for AI-generated chat title"""
    return await proxy_request("chat", "/chat/generate-title", request.method, request)

# Route definitions - Edit Service
@proxy_router.post("/edit-lexie")
@proxy_router.get("/edit-lexie")
async def edit_lexie_proxy(request: Request):
    """Proxy to edit service"""
    return await proxy_request("edit", "/edit-lexie", request.method, request)

@proxy_router.post("/refine-prompt")
@proxy_router.get("/refine-prompt")
async def refine_prompt_proxy(request: Request):
    """Proxy to edit service"""
    return await proxy_request("edit", "/refine-prompt", request.method, request)

@proxy_router.post("/process-markdown")
@proxy_router.get("/process-markdown")
async def process_markdown_proxy(request: Request):
    """Proxy to edit service"""
    return await proxy_request("edit", "/process-markdown", request.method, request)

# Route definitions - Text Calculation Service
@proxy_router.post("/calculate-text-changes")
@proxy_router.get("/calculate-text-changes")
async def calculate_text_changes_proxy(request: Request):
    """Proxy to text calculation service"""
    return await proxy_request("text_calculation", "/calculate-text-changes", request.method, request)

# Route definitions - Document Processing Service
@proxy_router.post("/extract-markdown")
@proxy_router.get("/extract-markdown")
async def extract_markdown_proxy(request: Request):
    """Proxy to document processing service"""
    return await proxy_request("document_processing", "/extract-markdown", request.method, request)

# Route definitions - IPOS Service
@proxy_router.post("/api/direct-matching")
@proxy_router.get("/api/direct-matching")
async def direct_matching_proxy(request: Request):
    """Proxy to IPOS service"""
    return await proxy_request("ipos", "/api/direct-matching", request.method, request)

@proxy_router.post("/api/similarity")
@proxy_router.get("/api/similarity")
async def similarity_proxy(request: Request):
    """Proxy to IPOS service"""
    return await proxy_request("ipos", "/api/similarity", request.method, request)

@proxy_router.post("/api/custom_draft")
@proxy_router.get("/api/custom_draft")
async def custom_draft_proxy(request: Request):
    """Proxy to IPOS service"""
    return await proxy_request("ipos", "/api/custom_draft", request.method, request)

@proxy_router.post("/api/specs-extraction")
@proxy_router.get("/api/specs-extraction")
async def specs_extraction_proxy(request: Request):
    """Proxy to IPOS service"""
    return await proxy_request("ipos", "/api/specs-extraction", request.method, request)

# Register the protected proxy router
app.include_router(proxy_router)

# Favicon proxy for grounding sources (same behaviour as monolith main.py)
FAVICON_ALLOWED_PATHS = ("/s2/favicons", "/faviconV2")
FAVICON_CORS_HEADERS = {
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Methods": "GET, OPTIONS",
    "Access-Control-Allow-Headers": "*",
}
FAVICON_PROXY_TIMEOUT = 8.0
FAVICON_PROXY_MAX_ATTEMPTS = 3


def _is_allowed_favicon_url(url: str) -> bool:
    try:
        parsed = urlparse(url)
        if parsed.scheme != "https":
            return False
        host = (parsed.netloc or "").lower().rstrip("/")
        path = (parsed.path or "").lower()
        if not any(path.startswith(p) for p in FAVICON_ALLOWED_PATHS):
            return False
        if host == "www.google.com" or host == "gstatic.com" or host.endswith(".gstatic.com"):
            return True
        return False
    except Exception:
        return False


@app.get("/favicon-proxy")
async def favicon_proxy(url: str = Query(..., description="Favicon URL to fetch (Google/gstatic only)")):
    """Proxy favicon requests from Google/gstatic so the add-in only hits the backend (no extra AppDomains)."""
    if not _is_allowed_favicon_url(url):
        raise HTTPException(status_code=400, detail="URL must be a Google or gstatic favicon URL")
    for attempt in range(FAVICON_PROXY_MAX_ATTEMPTS):
        try:
            async with httpx.AsyncClient(timeout=FAVICON_PROXY_TIMEOUT) as client:
                resp = await client.get(
                    url,
                    headers={"User-Agent": "LexieBackend/1.0 (Favicon Proxy)"},
                )
            if resp.status_code == 404:
                return Response(status_code=204, headers=FAVICON_CORS_HEADERS)
            resp.raise_for_status()
            content_type = resp.headers.get("Content-Type", "image/x-icon").split(";")[0].strip()
            if not content_type.startswith("image/"):
                content_type = "image/x-icon"
            return Response(
                content=resp.content,
                media_type=content_type,
                headers=FAVICON_CORS_HEADERS,
            )
        except HTTPException:
            raise
        except Exception as e:
            if attempt < FAVICON_PROXY_MAX_ATTEMPTS - 1:
                await asyncio.sleep(0.5 * (attempt + 1))
            else:
                logger.warning(f"Favicon proxy failed for {url[:80]} after {FAVICON_PROXY_MAX_ATTEMPTS} attempts: {e}")
                raise HTTPException(status_code=502, detail="Failed to fetch favicon")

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
        port = int(os.getenv("PORT", "8000"))
        logger.info(f"Starting API Gateway on port {port}...")
        uvicorn.run("main:app", host="0.0.0.0", port=port, reload=False)
    except Exception as e:
        logger.error(f"Failed to start server: {e}")
        sys.exit(1)

