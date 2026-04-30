from fastapi import FastAPI, HTTPException, Request, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import os
import uvicorn
from datetime import datetime, timezone
import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path

# Add backend directory to path for local development
backend_dir = Path(__file__).parent.parent.parent
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

# Import shared configuration and logging
from shared.config.logger import get_logger, configure_logging
from shared.config.env_config import ENVIRONMENT

# Configure logging
configure_logging()
logger = get_logger(__name__)

# Global state for services
services_state = {
    "startup_complete": False,
    "helper_available": False
}

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager for startup and shutdown"""
    # Startup
    logger.info("Starting Document Processing Service...")
    logger.info(f"Environment detected: {ENVIRONMENT}")
    
    try:
        # Check helper availability
        try:
            # Import from parent directory's helper.py
            import sys
            import pathlib
            parent_dir = pathlib.Path(__file__).parent.parent.parent
            sys.path.insert(0, str(parent_dir))
            from helper import process_document
            services_state["helper_available"] = True
            logger.info("Helper module loaded successfully")
        except Exception as e:
            services_state["helper_available"] = False
            logger.warning(f"Helper module not available: {e}")
        
        # Only mark startup complete AFTER all initialization is done
        services_state["startup_complete"] = True
        logger.info("Document Processing Service startup completed successfully")
        
    except Exception as e:
        logger.error(f"Document Processing Service startup failed: {e}")
        services_state["startup_complete"] = False
    
    yield
    
    # Shutdown
    logger.info("Shutting down Document Processing Service...")
    try:
        logger.info("Shutdown completed successfully")
    except Exception as e:
        logger.error(f"Error during shutdown: {e}")

# Initialize FastAPI with lifespan
app = FastAPI(
    title="Document Processing Service API",
    description="Document Processing Service for Lexie",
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
            "service": "document_processing",
            "services": {
                "helper_available": services_state["helper_available"],
                "startup_complete": services_state["startup_complete"]
            },
            "environment": ENVIRONMENT,
        }
        
        # Determine overall status
        if not services_state["startup_complete"]:
            health_status["status"] = "degraded"
        elif not services_state["helper_available"]:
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
        "message": "Document Processing Service API is running",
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

# Document processing endpoint
@app.post("/extract-markdown")
async def extract_markdown(file: UploadFile = File(...)):
    """Extract markdown from uploaded file"""
    if not services_state["helper_available"]:
        raise HTTPException(status_code=503, detail="Document processing service unavailable")
    
    try:
        # Import process_document function from backend root
        import sys
        import pathlib
        parent_dir = pathlib.Path(__file__).parent.parent.parent
        if str(parent_dir) not in sys.path:
            sys.path.insert(0, str(parent_dir))
        from helper import process_document
        
        text = await process_document(file)
        return {"text": text}
    except Exception as e:
        logger.error(f"Document processing failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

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
        port = int(os.getenv("PORT", "8004"))
        logger.info(f"Starting Document Processing Service on port {port}...")
        uvicorn.run("main:app", host="0.0.0.0", port=port, reload=False)
    except Exception as e:
        logger.error(f"Failed to start server: {e}")
        sys.exit(1)

