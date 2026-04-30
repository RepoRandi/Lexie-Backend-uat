from sentence_transformers import SentenceTransformer
from supabase import create_client, Client
from shared.config.logger import get_logger
from typing import Optional
from shared.utils.error_messages import get_user_friendly_stream_error, get_http_error_for_exception
import uuid

from shared.config.env_config import (
    GOOGLE_CLOUD_PROJECT, GOOGLE_CLOUD_LOCATION, GOOGLE_GENAI_USE_VERTEXAI,
    SUPABASE_URL, SUPABASE_SERVICE_KEY, ENVIRONMENT,
    SSL_KEYFILE, SSL_CERTFILE
)
from shared.config.model_config import DEFAULT_MODEL, get_model_for_tier
from shared.security.msal_auth import verify_msal_token as _verify_msal_token
from shared.security.headers import SecurityHeadersMiddleware

logger = get_logger(__name__)


def _resolve_model(model: Optional[str]) -> str:
    """Resolve tier ('fast'/'super') or model ID to actual model ID. Keeps model config server-side only."""
    if model in ("fast", "super"):
        return get_model_for_tier(model)
    return model or DEFAULT_MODEL

import asyncio
from fastapi import FastAPI, HTTPException, Request, Body, File, UploadFile, Form, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, field_validator
from fastapi.responses import JSONResponse, StreamingResponse, FileResponse, Response
import os
import base64
import hashlib
import uvicorn
from io import BytesIO
import platform
import json
import re
from datetime import datetime, timezone, timedelta
from typing import List, Optional, Dict, Any
from urllib.parse import urlparse
import requests
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from google.cloud import storage
from google.oauth2 import service_account
import vertexai
from starlette.concurrency import run_in_threadpool
from services.rag.llamaindex.llamaindex_api import router as llamaindex_router
from azure.identity import DefaultAzureCredential
import threading
import time
from azure.core.credentials import AzureKeyCredential
from azure.ai.documentintelligence import DocumentIntelligenceClient
from azure.ai.documentintelligence.models import (
    AnalyzeDocumentRequest,
    DocumentContentFormat,
    AnalyzeResult,
)
from shared.models.chat import ChatRequest, ChatMessage, DocumentContextRequest, MessagePreparationRequest, ContextAssemblyRequest, GenerateTitleRequest, OoxmlTrackedChangesRequest, ClassifyUserIntentRequest, AgentPostprocessRequest
from shared.memory.prompt_format import prepare_user_memories_for_model, coerce_user_memory_list
from vertexai.generative_models import GenerativeModel, GenerationConfig, Content, Part
from prompt import sys_prompt, user_prompt, schema, schema_summary, user_prompt_summary, sys_prompt_summary
from queue import Queue
from shortcuts import get_all_shortcuts, get_shortcuts_by_category, get_categories, get_shortcut_by_id
from dotenv import load_dotenv
import tempfile
import fitz
from docx import Document
import replicate
from transcribe.settings import SUPPORTED_AUDIO_FORMATS, TRANSCRIPTION_MODELS
from transcribe.gcs_service import upload_uploadfile_to_gcs
from transcribe.azure_job_trigger import enqueue_transcription_job

load_dotenv()

# Feature flags
# Toggle Vertex RAG functionality without removing code
# Default is False; set RAG_ENABLED=true in environment to enable
RAG_ENABLED = os.getenv("RAG_ENABLED", "false").lower() == "true"
logger.info(f"Feature flag - RAG_ENABLED: {RAG_ENABLED}")
LLAMAINDEX_ENABLED = os.getenv("LLAMAINDEX_ENABLED", "false").lower() == "true"
logger.info(f"Feature flag - LLAMAINDEX_ENABLED: {LLAMAINDEX_ENABLED}")
# Guard rails: limit editor to single-paragraph selection (multi-paragraph coming soon)
EDITOR_GUARD_RAILS_ENABLED = os.getenv("EDITOR_GUARD_RAILS_ENABLED", "true").lower() == "true"
logger.info(f"Feature flag - EDITOR_GUARD_RAILS_ENABLED: {EDITOR_GUARD_RAILS_ENABLED}")
# Beta: classify user intent (pure-chat vs mixed) before routing from Chat panel
CLASSIFY_CHAT_INTENT_BETA = os.getenv("CLASSIFY_CHAT_INTENT_BETA", "true").lower() == "true"
logger.info(f"Feature flag - CLASSIFY_CHAT_INTENT_BETA: {CLASSIFY_CHAT_INTENT_BETA}")

# Import helper modules with error handling
try:
    from helper import process_document as helper_process_document
    HELPER_AVAILABLE = True
    logger.info("Helper module loaded successfully")
except Exception as e:
    HELPER_AVAILABLE = False
    logger.warning(f"Helper module not available: {e}")

try:
    from shared.utils.vertexai_helper import chat_vertexai, edit_vertexai, refine_prompt_vertexai, chat_vertexai_stream, edit_vertexai_stream, agent_vertexai_stream, check_definitions_vertexai, check_references_vertexai, check_grammar_vertexai, check_legal_vertexai, check_citations_vertexai, format_citation_vertexai, detect_sections_vertexai, detect_headings_vertexai, categorize_uncategorized_usages_vertexai, classify_user_intent_for_routing, translate_to_english_vertexai
    VERTEXAI_AVAILABLE = True
    logger.info("VertexAI helper module loaded successfully")
except Exception as e:
    VERTEXAI_AVAILABLE = False
    logger.warning(f"VertexAI helper module not available: {e}")

# Import chat service modules for temporary solution
try:
    from services.chat.document_processor import DocumentProcessor
    from services.chat.message_preparer import MessagePreparer
    from services.chat.context_assembler import ContextAssembler
    from services.chat.ooxml_tracked_changes import extract_tracked_change_versions
    CHAT_SERVICE_MODULES_AVAILABLE = True
    logger.info("Chat service modules loaded successfully")
except Exception as e:
    CHAT_SERVICE_MODULES_AVAILABLE = False
    logger.warning(f"Chat service modules not available: {e}")

try:
    from shared.utils.markdown_processor import process_ai_output, detect_markdown
    MARKDOWN_AVAILABLE = True
    logger.info("Markdown processor module loaded successfully")
except Exception as e:
    MARKDOWN_AVAILABLE = False
    logger.warning(f"Markdown processor module not available: {e}")



# Global state for services
services_state = {
    "supabase": None,
    "google_cloud": False,
    "startup_complete": False
}

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager for startup and shutdown"""
    # Startup
    logger.info("Starting Lexie Backend Application...")
    logger.info(f"Environment detected: {ENVIRONMENT}")
    
    try:
        # Initialize Supabase if credentials are available
        if SUPABASE_URL and SUPABASE_SERVICE_KEY:
            try:
                services_state["supabase"] = create_client(SUPABASE_URL, SUPABASE_SERVICE_KEY)
                logger.info("Supabase client initialized successfully")
            except Exception as e:
                logger.error(f"Failed to initialize Supabase client: {e}")
                services_state["supabase"] = None
        else:
            logger.warning("Supabase credentials not available - database features disabled")
        
        # Check Google Cloud availability
        if GOOGLE_CLOUD_PROJECT and GOOGLE_CLOUD_LOCATION:
            try:
                from google.cloud import storage
                from google.oauth2 import service_account
                services_state["google_cloud"] = True
                logger.info("Google Cloud services available")
            except Exception as e:
                logger.warning(f"Google Cloud services not available: {e}")
                services_state["google_cloud"] = False
        else:
            logger.warning("Google Cloud credentials not available - cloud features disabled")
        
        # Pre-warm RAG instance if LlamaIndex is enabled
        # This initializes the RAG instance on startup to avoid slow first upload
        if LLAMAINDEX_ENABLED:
            try:
                logger.info("Pre-warming LlamaIndex RAG instance...")
                from services.rag.llamaindex.llamaindex_api import get_rag_instance
                # Initialize RAG instance in background thread to avoid blocking startup
                # The instance will be ready when first upload happens
                def prewarm_rag():
                    try:
                        rag = get_rag_instance()
                        logger.info("✅ LlamaIndex RAG instance pre-warmed successfully")
                    except Exception as e:
                        logger.warning(f"Failed to pre-warm RAG instance (will initialize on first use): {e}")
                
                # Start pre-warming in background thread
                prewarm_thread = threading.Thread(target=prewarm_rag, daemon=True)
                prewarm_thread.start()
                logger.info("RAG pre-warming started in background thread")
            except Exception as e:
                logger.warning(f"Could not pre-warm RAG instance: {e}. Will initialize on first use.")
        else:
            logger.info("LlamaIndex not enabled - skipping RAG pre-warming")
        
        # Semaphore to limit concurrent Vertex AI calls (allows multiple tabs to run in parallel)
        app.state.vertex_semaphore = asyncio.Semaphore(5)
        logger.info("Vertex AI concurrency semaphore initialized (max 5 concurrent calls)")
        # Job tracking for background document indexing (upload returns 202, indexing runs async)
        app.state.indexing_jobs = {}
        # Background anonymiser warmup
        def preload_anonymiser():
            try:
                from services.anonymise.anonymiser import warm_up
                warm_up()
                logger.info("✅ Anonymiser warmed up successfully in background thread")
            except Exception as e:
                logger.warning(f"Anonymiser warm-up failed: {e}")
                
        anon_thread = threading.Thread(target=preload_anonymiser, daemon=True)
        anon_thread.start()
        logger.info("Anonymiser warm-up started in background thread")

        # Track interactive requests (chat/edit) for adaptive embedding concurrency
        app.state.interactive_request_count = 0
        
        # Mark startup complete immediately now that heavy tasks are backgrounded
        services_state["startup_complete"] = True
        
    except Exception as e:
        logger.error(f"Application startup failed: {e}")
        services_state["startup_complete"] = False
    
    yield
    
    # Shutdown
    logger.info("Shutting down Lexie Backend Application...")
    try:
        # Cleanup any resources
        if services_state["supabase"]:
            logger.info("Closing Supabase connections...")
        logger.info("Shutdown completed successfully")
    except Exception as e:
        logger.error(f"Error during shutdown: {e}")

# Initialize FastAPI with lifespan
app = FastAPI(
    title="Lexie Backend API",
    description="Backend API for Lexie AI Assistant",
    version="1.0.0",
    lifespan=lifespan
)
from fastapi import WebSocket, WebSocketDisconnect
from services.transcription.live_transcriber import LiveTranscriber
import asyncio

# Import and include Document Manager router (Temporary Solution - Local JSON DB)
try:
    from services.document_manager import router as document_manager_router
    
    app.include_router(document_manager_router)
    logger.info("Document Manager router included (Stateless - Frontend manages all storage in IndexedDB)")
except Exception as e:
    logger.error(f"Failed to include Document Manager router: {e}")
    
@app.middleware("http")
async def debug_request_logger(request: Request, call_next):
    response = await call_next(request)
    return response

if LLAMAINDEX_ENABLED:
    app.include_router(llamaindex_router)
    logger.info("LLAMAIndex router included")
else:
    logger.info("LLAMAIndex router NOT included")

# CORS configuration with better error handling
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
                # Office add-in and SharePoint hosts
                "https://*.officeapps.live.com",
                "https://*.sharepoint.com",
                # Azure App Service origins
                # "https://lexieuat-gdafbxb6gzb6evbf.eastasia-01.azurewebsites.net",
                # "https://lexiebackenduat-d5a0c8h0eahrcddp.eastasia-01.azurewebsites.net",
                "https://www.getanalyst.today",
                "https://getanalyst.today",
                "https://uat.lexie-ai.com",
                "https://app.lexie-ai.com",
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
            r"|https://.*\.lexie-ai\.com"
        )
    except Exception as e:
        logger.error(f"Error parsing CORS regex: {e}")
        return r"https://.*\.officeapps\.live\.com|https://.*\.sharepoint\.com"

# THE WEBSOCKET WHICH INVOLVES TRANSCRIPTION (Chirp 3 via Speech v2):
@app.websocket("/ws/transcribe")
async def websocket_transcribe(ws: WebSocket):
    await ws.accept()

    audio_queue = asyncio.Queue()

    # Wait for an optional JSON config frame before audio begins.
    # If the first frame is binary audio we fall through with defaults.
    language_code = "en-GB"
    denoise = False
    first_msg = await ws.receive()
    if "text" in first_msg:
        import json as _json
        try:
            cfg = _json.loads(first_msg["text"])
            language_code = cfg.get("language", language_code)
            denoise = bool(cfg.get("denoise", False))
        except Exception:
            pass
        if first_msg.get("text") == "END":
            await ws.close()
            return
    elif "bytes" in first_msg:
        await audio_queue.put(first_msg["bytes"])

    transcriber = LiveTranscriber(
        language_code=language_code,
        denoise=denoise,
    )

    async def receive_audio():
        try:
            while True:
                msg = await ws.receive()
                if "bytes" in msg:
                    await audio_queue.put(msg["bytes"])
                elif msg.get("text") == "END":
                    break
        except WebSocketDisconnect:
            pass
        finally:
            await audio_queue.put(None)

    receiver_task = asyncio.create_task(receive_audio())

    try:
        async for result in transcriber.stream(audio_queue):
            await ws.send_json(result)
    except Exception as e:
        logger.error(f"WebSocket transcription error: {e}")
        try:
            friendly = get_user_friendly_stream_error(e)
            await ws.send_json({"error": friendly["content"]})
        except Exception:
            pass
    finally:
        receiver_task.cancel()
        try:
            await ws.close()
        except Exception:
            pass


# Health check endpoint with detailed status
@app.get("/api/health")
async def health_check():
    """Comprehensive health check endpoint"""
    try:
        health_status = {
            "status": "healthy" if services_state["startup_complete"] else "degraded",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "services": {
                "supabase": services_state["supabase"] is not None,
                "google_cloud": services_state["google_cloud"],
                "startup_complete": services_state["startup_complete"]
            },
            "modules": {
                "helper": HELPER_AVAILABLE,
                "vertexai": VERTEXAI_AVAILABLE,
                "markdown": MARKDOWN_AVAILABLE
            },
            "environment": ENVIRONMENT,
            "cors": "configured"
        }
        
        # Determine overall status
        if not services_state["startup_complete"]:
            health_status["status"] = "degraded"
        elif not any([services_state["supabase"], services_state["google_cloud"]]):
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
        "message": "Lexie Backend API is running",
        "version": "1.0.0",
        "environment": ENVIRONMENT,
        "timestamp": datetime.now(timezone.utc).isoformat()
    })
    
# endpoint for website to book a demo
class DemoRequest(BaseModel):
    name: str
    company: str
    email: str
    # phone: str
    # contact_method: str
    
BOOK_DEMO_EMAIL = os.getenv("BOOK_DEMO_EMAIL")
GRAPH_API_ENDPOINT = f"https://graph.microsoft.com/v1.0/users/{BOOK_DEMO_EMAIL}/sendMail"

@app.post("/api/website/book_demo")
async def book_demo(form: DemoRequest):
    credential = DefaultAzureCredential()
    token = credential.get_token("https://graph.microsoft.com/.default")
    access_token = token.token

    email_body = f"""
        New Book a Demo request:
        Name: {form.name}
        Email: {form.email}
        Company: {form.company}
    """

    email_payload = {
        "message": {
            "subject": f"[Demo Booking] {form.name} from {form.company}",
            "body": {"contentType": "Text", "content": email_body},
            "toRecipients": [{"emailAddress": {"address": BOOK_DEMO_EMAIL}}]
        },
        "saveToSentItems": True
    }

    headers = {
        "Authorization": f"Bearer {access_token}",
        "Content-Type": "application/json"
    }

    response = requests.post(GRAPH_API_ENDPOINT, headers=headers, json=email_payload)

    if response.status_code != 202:
        raise HTTPException(status_code=500, detail=f"Failed to send email: {response.text}")

    return {"message": "Demo request sent successfully!"}

# CORS test endpoint
@app.get("/api/test-cors")
async def test_cors(request: Request):
    """Test CORS configuration"""
    try:
        origin = request.headers.get('origin', 'No origin header')
        logger.info(f"CORS test from origin: {origin}")
        return {
            "message": "CORS test successful",
            "origin": origin,
            "cors_configured": True,
            "allowed_origins": get_cors_origins(),
            "origin_regex": get_cors_regex()
        }
    except Exception as e:
        logger.error(f"CORS test failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Feature flags endpoint
@app.get("/api/feature-flags")
async def get_feature_flags():
    try:
        return {
            "RAG_ENABLED": RAG_ENABLED,
            "EDITOR_GUARD_RAILS_ENABLED": EDITOR_GUARD_RAILS_ENABLED,
            "CLASSIFY_CHAT_INTENT_BETA": CLASSIFY_CHAT_INTENT_BETA,
        }
    except Exception as e:
        logger.error(f"Failed to get feature flags: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Paths that do NOT require MSAL authentication
PUBLIC_PATHS = {
    "/",
    "/api/health",
    "/api/test-cors",
    "/api/feature-flags",
    "/api/website/book_demo",
    "/debug-ping",
    "/favicon-proxy",
    "/openapi.json",
    "/docs",
    "/redoc",
}

PUBLIC_PATH_PREFIXES = (
    "/api/shortcuts",
    "/anonymise/download/",
    "/transcribe/audio/",
)

def _is_public_path(path: str) -> bool:
    if path in PUBLIC_PATHS:
        return True
    if path.startswith(PUBLIC_PATH_PREFIXES):
        return True
    if path.startswith("/ws/"):
        return True
    return False

# MSAL authentication middleware
async def msal_auth_middleware(request: Request, call_next):
    """Enforce MSAL token on all non-public endpoints."""
    if request.method == "OPTIONS":
        return await call_next(request)

    if _is_public_path(request.url.path):
        return await call_next(request)

    try:
        claims = _verify_msal_token(request)
        request.state.user_claims = claims
    except HTTPException as auth_exc:
        logger.warning("MSAL auth failed for %s %s: %s", request.method, request.url.path, auth_exc.detail)
        return JSONResponse(
            status_code=auth_exc.status_code,
            content={"error": auth_exc.detail},
        )

    return await call_next(request)

# Service availability check middleware
async def check_service_availability(request: Request, call_next):
    """Middleware to check if required services are available"""
    if request.url.path in ["/", "/api/health", "/api/test-cors"]:
        return await call_next(request)
    
    if not services_state["startup_complete"]:
        return JSONResponse(
            status_code=503,
            content={"error": "Service is starting up, please try again in a moment"}
        )
    
    response = await call_next(request)
    return response

# Add middleware (order matters: first added = outermost wrapper)
app.middleware("http")(check_service_availability)
app.middleware("http")(msal_auth_middleware)
app.add_middleware(SecurityHeadersMiddleware)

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

# Pydantic Models
class MemoryRequest(BaseModel):
    user_id: str
    content: str

class MemorySettingsRequest(BaseModel):
    user_id: str
    memories_enabled: bool

# Memory API Endpoints - REMOVED
# Memory functionality has been moved to client-side IndexedDB storage
# All memory operations are now handled in the frontend via unifiedCache.js
# These endpoints are no longer needed since we switched from Supabase to IndexedDB

# Data models
class UserContext(BaseModel):
    user_id: str
    context: str

class UserDomainPreference(BaseModel):
    user_id: str
    domain_preference: str
    timestamp: str

# User preferences endpoints - using local JSON storage (NOT Supabase)
PREFERENCES_DB_PATH = Path(__file__).parent / "data" / "user_preferences_db.json"
PREFERENCES_DB_PATH.parent.mkdir(parents=True, exist_ok=True)

def get_preferences_db():
    """Load user preferences from local JSON file"""
    try:
        if PREFERENCES_DB_PATH.exists():
            with open(PREFERENCES_DB_PATH, "r") as f:
                return json.load(f)
        return {"preferences": []}
    except Exception as e:
        logger.error(f"Failed to load preferences DB: {e}")
        return {"preferences": []}

def save_preferences_db(db):
    """Save user preferences to local JSON file"""
    try:
        with open(PREFERENCES_DB_PATH, "w") as f:
            json.dump(db, f, indent=2)
    except Exception as e:
        logger.error(f"Failed to save preferences DB: {e}")
        raise HTTPException(status_code=500, detail="Failed to save preferences")

@app.post("/save_domain_preference")
def save_domain_preference(preference: UserDomainPreference):
    """Save user domain preference to local JSON storage (NOT Supabase)"""
    try:
        db = get_preferences_db()
        ts = preference.timestamp or datetime.now(timezone.utc).isoformat()
        
        # Find existing preference for this user
        prefs = db.get("preferences", [])
        existing_idx = next((i for i, p in enumerate(prefs) if p.get("user_id") == preference.user_id), None)
        
        new_pref = {
            "user_id": preference.user_id,
            "domain_preference": preference.domain_preference,
            "domain_use_case": preference.domain_preference,  # For compatibility
            "timestamp": ts
        }
        
        if existing_idx is not None:
            prefs[existing_idx] = new_pref
        else:
            prefs.append(new_pref)
        
        db["preferences"] = prefs
        save_preferences_db(db)
        
        logger.info(f"Saved domain preference for user {preference.user_id} to local storage")
        return {"message": "Domain preference saved successfully"}
    except Exception as e:
        logger.error(f"Failed to save domain preference: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to save domain preference: {e}")

@app.get("/get_domain_preference/{user_id}")
def get_domain_preference(user_id: str):
    """Get user domain preference from local JSON storage (NOT Supabase)"""
    logger.info(f"Domain preference request received for user: {user_id}")
    
    try:
        db = get_preferences_db()
        prefs = db.get("preferences", [])
        
        # Find most recent preference for this user
        user_prefs = [p for p in prefs if p.get("user_id") == user_id]
        
        if not user_prefs:
            logger.info(f"No domain preference found for {user_id}, returning default")
            return {
                "user_id": user_id,
                "domain_preference": "general",
                "domain_use_case": "general",
                "timestamp": datetime.now(timezone.utc).isoformat()
            }
        
        # Sort by timestamp descending and get most recent
        user_prefs.sort(key=lambda x: x.get("timestamp", ""), reverse=True)
        payload = user_prefs[0]
        
        logger.info(f"Domain preference fetched for {user_id}: {payload.get('domain_preference', 'general')}")
        return payload
    except Exception as e:
        logger.error(f"Failed to get domain preference: {e}", exc_info=True)
        # Return default instead of 500 error - fail gracefully
        logger.warning(f"Returning default domain preference for {user_id} due to error: {str(e)}")
        return {
            "user_id": user_id,
            "domain_preference": "general",
            "domain_use_case": "general",
            "timestamp": datetime.now(timezone.utc).isoformat()
        }

# Document processing endpoint with availability check
@app.post("/extract-markdown")
async def extract_markdown(file: UploadFile = File(...)):
    """Extract markdown from uploaded file"""
    if not HELPER_AVAILABLE:
        raise HTTPException(status_code=503, detail="Document processing service unavailable")
    
    try:
        text = await helper_process_document(file)
        return {"text": text}
    except Exception as e:
        logger.error(f"Document processing failed: {e}")
        status_code, detail = get_http_error_for_exception(e)
        raise HTTPException(status_code=status_code, detail=detail)


# Translate to English: accepts JSON text or multipart files (PDF/DOCX)
class TranslateTextRequest(BaseModel):
    text: str = ""


@app.post("/translate")
async def translate_to_english(request: Request):
    """
    Translate document content to English. Accepts either:
    - application/json body: { "text": "..." } (e.g. from current selection)
    - multipart/form-data: one or more files (PDF, DOCX); text is extracted then translated.
    Returns { "original": "<markdown>", "translated": "<markdown>" }.
    """
    if not VERTEXAI_AVAILABLE:
        raise HTTPException(status_code=503, detail="Translation service unavailable")
    content_type = (request.headers.get("content-type") or "").lower()
    original = ""
    is_html = False
    if "application/json" in content_type:
        try:
            body = await request.json()
            original = (body.get("text") or "").strip()
        except Exception as e:
            raise HTTPException(status_code=400, detail="Invalid JSON body; expect { \"text\": \"...\" }")
        if not original:
            raise HTTPException(status_code=400, detail="JSON body must contain non-empty \"text\"")
    else:
        if not HELPER_AVAILABLE:
            raise HTTPException(status_code=503, detail="Document processing service unavailable for file uploads")
        try:
            form = await request.form()
            files = form.getlist("file") or form.getlist("files") or []
            if not files:
                raise HTTPException(status_code=400, detail="No files uploaded; send multipart with 'file' or 'files'")
            parts = []
            for f in files:
                if hasattr(f, "read") and (getattr(f, "filename", None) or getattr(f, "name", None)):
                    filename = getattr(f, "filename", "") or getattr(f, "name", "")
                    if filename.lower().endswith(".docx"):
                        import mammoth
                        import io
                        file_bytes = await f.read()
                        style_map = "u => u\nstrike => s\nhighlight => mark\n"
                        result = mammoth.convert_to_html(io.BytesIO(file_bytes), style_map=style_map)
                        if result.value and result.value.strip():
                            parts.append(result.value.strip())
                            is_html = True
                    else:
                        part = await helper_process_document(f)
                        if part and part.strip():
                            parts.append(part.strip())
            original = "\n\n---\n\n".join(parts) if parts else ""
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Translate file extraction failed: {e}")
            raise HTTPException(status_code=400, detail=str(e))
        if not original:
            raise HTTPException(status_code=400, detail="No text could be extracted from the uploaded files")
    try:
        translated = await asyncio.to_thread(translate_to_english_vertexai, original, is_html=is_html)
    except Exception as e:
        logger.exception("Translate API failed (check Vertex AI config, model availability, and credentials on this environment): %s", e)
        status_code, detail = get_http_error_for_exception(e)
        raise HTTPException(status_code=status_code, detail=detail)
    return {"original": original, "translated": translated or ""}


class ExportMarkdownToDocxRequest(BaseModel):
    content: str = ""


@app.post("/export-markdown-to-docx")
async def export_markdown_to_docx(request: ExportMarkdownToDocxRequest):
    """
    Convert markdown text to a Word document and return it as a downloadable file.
    Used by the Translate result page to export the translated text as DOCX.
    """
    if not MARKDOWN_AVAILABLE:
        raise HTTPException(status_code=503, detail="Document export service unavailable")
    content = (request.content or "").strip()
    if not content:
        raise HTTPException(status_code=400, detail="Content is required")
    try:
        doc_base64 = await asyncio.to_thread(process_ai_output, content, "word")
        doc_bytes = base64.b64decode(doc_base64)
    except Exception as e:
        logger.error(f"Export markdown to DOCX failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    filename = "translation.docx"
    return Response(
        content=doc_bytes,
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


# ---------------------------------------------------------------------------
# Anonymisation endpoints (local PII detection via Presidio)
# ---------------------------------------------------------------------------

ANONYMISER_AVAILABLE = False
try:
    from services.anonymise.anonymiser import anonymise_docx, warm_up as _anonymiser_warm_up
    ANONYMISER_AVAILABLE = True
except Exception as _anon_err:
    logger.warning(f"Anonymiser service unavailable: {_anon_err}")

# In-memory store for anonymised DOCX downloads (keyed by hash)
_anon_download_store: Dict[str, bytes] = {}


@app.post("/anonymise")
async def anonymise_document(request: Request):
    """
    Anonymise a DOCX document. Accepts multipart/form-data with a single DOCX file.
    Returns JSON with original_html, anonymised_html, entities list, and a
    download_id that can be used with /anonymise/download to fetch the DOCX.
    """
    if not ANONYMISER_AVAILABLE:
        raise HTTPException(status_code=503, detail="Anonymisation service unavailable. Install presidio-analyzer, presidio-anonymizer, spacy, and run: python -m spacy download en_core_web_lg")

    try:
        form = await request.form()
        file = form.get("file")
        if file is None:
            files_list = form.getlist("file") or form.getlist("files")
            file = files_list[0] if files_list else None
        if file is None or not hasattr(file, "read"):
            raise HTTPException(status_code=400, detail="No file uploaded. Send multipart/form-data with a 'file' field containing a DOCX.")

        docx_bytes = await file.read()
        if len(docx_bytes) == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        entities_to_redact = None
        etr_raw = form.get("entities_to_redact")
        if etr_raw is not None and isinstance(etr_raw, str) and etr_raw.strip():
            try:
                etr = json.loads(etr_raw)
                if isinstance(etr, list):
                    entities_to_redact = [str(x) for x in etr]
            except (json.JSONDecodeError, TypeError):
                pass

        result = await asyncio.to_thread(anonymise_docx, docx_bytes, 0.4, entities_to_redact)

        download_id = hashlib.sha256(result["anonymised_docx_bytes"][:1024] + str(len(result["anonymised_docx_bytes"])).encode()).hexdigest()[:16]
        _anon_download_store[download_id] = result["anonymised_docx_bytes"]

        return {
            "original_html": result["original_html"],
            "anonymised_html": result["anonymised_html"],
            "entities": result["entities"],
            "download_id": download_id,
            "entity_count": len(result["entities"]),
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Anonymisation failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/anonymise/download/{download_id}")
async def download_anonymised_document(download_id: str):
    """Download a previously anonymised DOCX document by its download_id."""
    docx_bytes = _anon_download_store.get(download_id)
    if docx_bytes is None:
        raise HTTPException(status_code=404, detail="Download not found or expired. Please re-run anonymisation.")
    return Response(
        content=docx_bytes,
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers={"Content-Disposition": f'attachment; filename="anonymised.docx"'},
    )


# Chat and AI endpoints with availability checks

class EditRequest(BaseModel):
    # Accept either pre-built prompt OR component fields to build prompt
    prompt: Optional[str] = None
    # Component fields for building prompt
    template: Optional[str] = "improve"
    custom_instructions: Optional[str] = ""
    document_content: Optional[str] = ""
    attached_doc_context: Optional[str] = None
    use_insertion_point: Optional[bool] = False
    model: Optional[str] = DEFAULT_MODEL
    domain_use_case: Optional[str] = "general"
    user_memories: Optional[List[Any]] = None
    personalization_prompt: Optional[str] = None
    party_favorable_context: Optional[Dict] = None
    # Fingerprinting support (Phase 1)
    paragraph_map: Optional[Dict[str, Any]] = None  # {para_id: text} or {para_id: {text, hash}}
    doc_version: Optional[int] = 1
    enable_fingerprinting: Optional[bool] = False  # Opt-in for backward compatibility

    @field_validator("user_memories", mode="before")
    @classmethod
    def _coerce_edit_user_memories(cls, v):
        return coerce_user_memory_list(v)

class MarkdownProcessRequest(BaseModel):
    text: str
    output_format: str = "text"  # "text" or "word"

class TextChangeCalculationRequest(BaseModel):
    original_text: str
    processed_text: str
    run_boundaries: Optional[List[int]] = None


def sanitize_text_for_json(text):
    """
    Sanitize text content to remove control characters and other problematic
    characters that might break JSON encoding/parsing.
    
    This is especially important for text extracted from Word documents which
    may contain hidden formatting characters, control characters, etc.
    
    Note: JSON encoding with ensure_ascii=False will properly escape Unicode characters,
    so we mainly need to remove control characters that aren't properly escaped.
    """
    if not text:
        return ""
    
    import re
    
    # Convert to string if not already
    sanitized = str(text)
    
    # Remove null bytes and other problematic control characters
    # Keep: tabs (0x09), newlines (0x0A, 0x0D), but remove others
    # This is important - JSON.stringify will escape \n and \t, but other control chars might cause issues
    sanitized = re.sub(r'[\x00-\x08\x0B-\x0C\x0E-\x1F\x7F-\x9F]', '', sanitized)
    
    # Replace non-breaking spaces with regular spaces (they're preserved but normalized)
    sanitized = sanitized.replace('\u00A0', ' ')
    
    # Normalize line endings to \n (JSON will escape this properly)
    sanitized = sanitized.replace('\r\n', '\n').replace('\r', '\n')
    
    # Remove any remaining problematic Unicode characters that might break JSON
    # Specifically remove unpaired surrogates and other problematic ranges
    sanitized = re.sub(r'[\uD800-\uDFFF]', '', sanitized)  # Remove unpaired surrogates
    
    return sanitized

def sanitize_data_for_json(data):
    """
    Recursively sanitize data for JSON serialization by cleaning strings and
    walking lists/dicts to ensure all values are safe for json.dumps.
    """
    try:
        if data is None:
            return None
        if isinstance(data, str):
            return sanitize_text_for_json(data)
        if isinstance(data, (int, float, bool)):
            return data
        if isinstance(data, (list, tuple)):
            return [sanitize_data_for_json(v) for v in data]
        if isinstance(data, dict):
            return {sanitize_text_for_json(str(k)): sanitize_data_for_json(v) for k, v in data.items()}
        return sanitize_text_for_json(str(data))
    except Exception:
        return sanitize_text_for_json(str(data))

def generate_streaming_json(stream_generator):
    """
    Generator function that yields NDJSON strings from a stream of dictionaries.
    Each yielded item is a UTF-8 encoded bytestring representing a single JSON object,
    terminated by a newline character.
    """
    import json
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

                if chunks_yielded <= 10:
                    logger.debug(f"Yielding chunk #{chunks_yielded} (processed: {chunks_processed})")

            except (TypeError, ValueError) as e:
                logger.error(f"Failed to serialize chunk to JSON: {e}")
                logger.error(f"Problematic chunk data: {chunk_dict}")
                # Yield a user-friendly error (no technical details)
                friendly = get_user_friendly_stream_error(e)
                error_payload = {
                    "type": "error",
                    "content": friendly["content"],
                    "done": True
                }
                yield (json.dumps(error_payload) + "\n").encode('utf-8')
                break  # Stop processing after a serialization error
    
    except Exception as e:
        logger.error(f"Error in streaming generator: {e}", exc_info=True)
        # Yield a user-friendly error so the client shows a clear message (not raw exception)
        friendly = get_user_friendly_stream_error(e)
        error_payload = {
            "type": "error",
            "content": friendly["content"],
            "done": True
        }
        yield (json.dumps(error_payload) + "\n").encode('utf-8')
    finally:
        logger.info(f"Stream completed. Total chunks processed: {chunks_processed}, Total chunks yielded: {chunks_yielded}")

# @app.post("/chat-lexie")
# async def chat_lexie(request: ChatRequest):
#     """Chat with Lexie AI"""
#     if not VERTEXAI_AVAILABLE:
#         raise HTTPException(status_code=503, detail="Lexie service unavailable")
    
#     try:
#         logger.info(f"🔧 Chat request - model: {request.model}, domain: {request.domain_use_case}")
        
#         formatted_contents = []
#         for msg in request.messages:
#             role = 'model' if msg.role == 'assistant' else msg.role
#             formatted_contents.append({
#                 'role': role,
#                 'parts': [{'text': msg.content}]
#             })
            
#         result = chat_vertexai(formatted_contents, request.model, request.domain_use_case)
#         logger.info("✅ Chat response generated successfully")
#         return {"response": result}

#     except Exception as e:
#         logger.error(f"❌ Chat generation failed: {e}")
#         raise HTTPException(status_code=500, detail=f"Chat generation failed: {e}")

# @app.post("/edit-lexie")
# async def edit_lexie(request: EditRequest):
#     """Edit text with Lexie AI"""
#     if not VERTEXAI_AVAILABLE:
#         raise HTTPException(status_code=503, detail="Lexie service unavailable")
    
#     try:
#         logger.info(f"🔧 Edit request - model: {request.model}, domain: {request.domain_use_case}")
        
#         result = edit_vertexai(request.prompt, model=request.model, domain_use_case=request.domain_use_case)
        
#         if result and MARKDOWN_AVAILABLE and detect_markdown(result):
#             logger.info("🔧 Processing markdown in AI output")
#             processed_result = process_ai_output(result, "text")
#             return {"response": processed_result}
#         else:
#             return {"response": result}

#     except Exception as e:
#         logger.error(f"❌ Edit generation failed: {e}")
#         raise HTTPException(status_code=500, detail=f"Edit generation failed: {e}")

@app.post("/chat-lexie")
async def chat_lexie(http_request: Request, request: ChatRequest, stream: bool = Query(None, description="Enable/disable streaming responses (default: True)")):
    """
    Chat with Lexie AI
    Now handles document content, message preparation, and domain preference server-side
    """
    if not VERTEXAI_AVAILABLE:
        raise HTTPException(status_code=503, detail="Lexie service unavailable")
    
    try:
        use_streaming = stream if stream is not None else True
        resolved_model = _resolve_model(request.model)
        logger.info(f"Chat request - model: {resolved_model}, domain: {request.domain_use_case}, stream: {use_streaming}")
        
        # Use memories provided in request
        user_memories_list = prepare_user_memories_for_model(
            request.user_memories,
            request.conversation_id,
        )
        if user_memories_list:
            logger.info(f"Using {len(user_memories_list)} user memory lines for model context")

        # Use chat service modules if available, otherwise fallback to simple formatting
        if CHAT_SERVICE_MODULES_AVAILABLE:
            # Convert ChatMessage objects to dicts for message preparer
            conversation_messages = [
                {
                    "role": msg.role,
                    "content": msg.content,
                    "isGreeting": msg.isGreeting,
                    "doNotCache": msg.doNotCache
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
                document_cleaned=getattr(request, "document_cleaned", None),
                document_accepted=getattr(request, "document_accepted", None),
                document_full_context_optional=getattr(request, "document_full_context_optional", None),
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
        else:
            # Fallback: simple formatting without message preparation
            formatted_contents = []
            for msg in request.messages:
                role = 'model' if msg.role == 'assistant' else msg.role
                formatted_contents.append({
                    'role': role,
                    'parts': [{'text': msg.content}]
                })

        # Inject inline images into the last user message's parts for multimodal Gemini support
        if request.inline_images:
            ALLOWED_IMAGE_MIME = {"image/png", "image/jpeg", "image/webp", "image/heic", "image/heif"}
            MAX_IMAGE_SIZE = 7 * 1024 * 1024  # 7 MB
            image_parts = []
            for img in request.inline_images:
                if img.mime_type not in ALLOWED_IMAGE_MIME:
                    raise HTTPException(status_code=400, detail=f"Unsupported image type: {img.mime_type}. Supported: PNG, JPEG, WEBP, HEIC, HEIF.")
                raw_bytes = base64.b64decode(img.data)
                if len(raw_bytes) > MAX_IMAGE_SIZE:
                    raise HTTPException(status_code=400, detail="Image exceeds the 7 MB size limit.")
                image_parts.append({"inline_data": {"mime_type": img.mime_type, "data": img.data}})
            if image_parts:
                for msg in reversed(formatted_contents):
                    if msg["role"] == "user":
                        msg["parts"].extend(image_parts)
                        break
                logger.info(f"Injected {len(image_parts)} inline image(s) into last user message")

        # When user chose Agent mode (or classifier said mixed), route to edit flow and stream edit output as chat
        force_intent = getattr(request, "force_intent", None)
        if force_intent == "mixed":
            doc = (request.document_content or "").strip() or "(No document content provided)"
            user_req = (request.user_message_text or "").strip()
            if not user_req and request.messages:
                for m in reversed(request.messages):
                    if getattr(m, "role", None) == "user":
                        user_req = (m.content or "").strip()
                        break
            user_req = user_req or "(No user request)"
            edit_prompt = f"""The user is in the Chat panel with Agent mode. They want edits applied to the open Word document.

Document content:
{doc}

User request:
{user_req}

Provide the edited text or changes to apply. Output only the revised content suitable for the document, no meta-commentary."""
            logger.info("Chat force_intent=mixed: routing to edit stream")
            if use_streaming:
                cancelled = threading.Event()
                q = Queue()

                def stream_to_queue():
                    try:
                        stream_generator = edit_vertexai_stream(
                            edit_prompt,
                            model=request.model,
                            domain_use_case=request.domain_use_case or "general",
                            user_memories=user_memories_list,
                            personalization_prompt=request.personalization_prompt,
                            party_favorable_context=request.party_favorable_context,
                        )
                        for chunk in stream_generator:
                            if cancelled.is_set():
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
                    media_type="application/x-ndjson",
                )
            else:
                async with http_request.app.state.vertex_semaphore:
                    result = await run_in_threadpool(
                        edit_vertexai,
                        edit_prompt,
                        request.model,
                        request.domain_use_case or "general",
                    )
                logger.info("Chat force_intent=mixed: edit response generated")
                return {"response": result or ""}
            
        if use_streaming:
            # When the client disconnects (e.g. user clicks stop), stop pulling from Vertex to save tokens
            cancelled = threading.Event()
            q = Queue()

            def stream_to_queue():
                try:
                    stream_generator = chat_vertexai_stream(
                        formatted_contents,
                        resolved_model,
                        request.domain_use_case,
                        user_memories=user_memories_list,
                        personalization_prompt=request.personalization_prompt,
                        party_favorable_context=request.party_favorable_context
                    )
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
            # Non-streaming: run Vertex in thread pool so other requests can run concurrently
            async with http_request.app.state.vertex_semaphore:
                result = await run_in_threadpool(
                    chat_vertexai,
                    formatted_contents,
                    resolved_model,
                    request.domain_use_case,
                    user_memories=user_memories_list,
                    personalization_prompt=request.personalization_prompt,
                    party_favorable_context=request.party_favorable_context,
                )
            logger.info("Chat response generated successfully")
            return {"response": result}

    except Exception as e:
        logger.error(f"Chat generation failed: {e}", exc_info=True)
        status_code, detail = get_http_error_for_exception(e)
        raise HTTPException(status_code=status_code, detail=detail)


@app.post("/agent-lexie")
async def agent_lexie(http_request: Request, request: ChatRequest, stream: bool = Query(None, description="Enable/disable streaming responses (default: True)")):
    """
    Agent route: same request/response shape as chat-lexie (thinking signifiers, streaming, output format).
    Only difference is the system prompt (agent prompt). Used when user intent is classified as mixed.
    """
    if not VERTEXAI_AVAILABLE:
        raise HTTPException(status_code=503, detail="Lexie service unavailable")
    try:
        use_streaming = stream if stream is not None else True
        resolved_model = _resolve_model(request.model)
        logger.info(f"Agent request - model: {resolved_model}, domain: {request.domain_use_case}, stream: {use_streaming}")
        user_memories_list = prepare_user_memories_for_model(
            request.user_memories,
            request.conversation_id,
        )
        if CHAT_SERVICE_MODULES_AVAILABLE:
            conversation_messages = [
                {"role": msg.role, "content": msg.content, "isGreeting": msg.isGreeting, "doNotCache": msg.doNotCache}
                for msg in request.messages
            ]
            prepared_messages = MessagePreparer.prepare_messages_for_ai(
                conversation_messages=conversation_messages,
                document_content=request.document_content,
                document_title=request.document_title,
                context_messages=request.conversation_context.get("context_messages") if request.conversation_context else None,
                shortcut_prompt=request.shortcut_prompt,
                user_message_text=request.user_message_text,
                prompt_content_for_ai=request.prompt_content_for_ai,
                max_tokens=100000,
                document_cleaned=getattr(request, "document_cleaned", None),
                document_accepted=getattr(request, "document_accepted", None),
                document_full_context_optional=getattr(request, "document_full_context_optional", None),
            )
            formatted_contents = [
                {"role": msg.get("role", "user"), "parts": [{"text": msg.get("content", "")}]}
                for msg in prepared_messages
            ]
        else:
            formatted_contents = [
                {"role": "model" if msg.role == "assistant" else msg.role, "parts": [{"text": msg.content}]}
                for msg in request.messages
            ]

        # Inject inline images into the last user message's parts (same as chat-lexie)
        if request.inline_images:
            ALLOWED_IMAGE_MIME = {"image/png", "image/jpeg", "image/webp", "image/heic", "image/heif"}
            MAX_IMAGE_SIZE = 7 * 1024 * 1024
            image_parts = []
            for img in request.inline_images:
                if img.mime_type not in ALLOWED_IMAGE_MIME:
                    raise HTTPException(status_code=400, detail=f"Unsupported image type: {img.mime_type}. Supported: PNG, JPEG, WEBP, HEIC, HEIF.")
                raw_bytes = base64.b64decode(img.data)
                if len(raw_bytes) > MAX_IMAGE_SIZE:
                    raise HTTPException(status_code=400, detail="Image exceeds the 7 MB size limit.")
                image_parts.append({"inline_data": {"mime_type": img.mime_type, "data": img.data}})
            if image_parts:
                for msg in reversed(formatted_contents):
                    if msg["role"] == "user":
                        msg["parts"].extend(image_parts)
                        break
                logger.info(f"Agent: injected {len(image_parts)} inline image(s) into last user message")

        if use_streaming:
            cancelled = threading.Event()
            q = Queue()

            def stream_to_queue():
                try:
                    stream_generator = agent_vertexai_stream(
                        formatted_contents,
                        resolved_model,
                        request.domain_use_case or "general",
                        user_memories=user_memories_list,
                        personalization_prompt=request.personalization_prompt,
                        party_favorable_context=request.party_favorable_context,
                    )
                    for chunk in stream_generator:
                        if cancelled.is_set():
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
            async with http_request.app.state.vertex_semaphore:
                def run_agent_sync():
                    out = ""
                    for chunk in agent_vertexai_stream(
                        formatted_contents,
                        resolved_model,
                        request.domain_use_case or "general",
                        user_memories=user_memories_list,
                        personalization_prompt=request.personalization_prompt,
                        party_favorable_context=request.party_favorable_context,
                    ):
                        if chunk.get("type") == "text" and chunk.get("content"):
                            out += chunk["content"]
                        elif chunk.get("type") == "done" and chunk.get("content"):
                            out = chunk.get("content", out)
                    return out or ""
                result = await run_in_threadpool(run_agent_sync)
            return {"response": result}
    except Exception as e:
        logger.error(f"Agent generation failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Agent generation failed: {e}")


# Replicate GPT-5-nano model for chat title generation
REPLICATE_TITLE_MODEL = "openai/gpt-5-nano"
# Minimum seconds between starting Replicate title calls (avoids burst rate limits)
REPLICATE_TITLE_GATE_SECONDS = 1.5
_replicate_title_lock = asyncio.Lock()
_replicate_title_last_start = 0.0  # time.monotonic() when last call started

CHAT_TITLE_SYSTEM_PROMPT = """The following is a QA conversation. Create a title for it. For a Q and A conversation, the title should function as a compact statement of the central question answered by the exchange, expressed in clear and neutral language. You should first identify the primary problem or uncertainty that the conversation resolves, and frame the title around that problem rather than around the conversational process itself. Avoid references to dialogue, discussion, or back and forth, and avoid narrative or emotive phrasing. The title should describe the substance of the exchange in a way that remains intelligible and useful when read on its own, for example in a list of conversations or a search result.

Keep the title between 6 and 8 words.

CRITICAL: Your response must contain NOTHING but the title itself. Do not add any prefix, suffix, or explanation. Do not write "Title is:", "I understand. Here is what I will use as a title:", or anything similar. Output only the title—no quotation marks, no extra words, no further additions."""


@app.post("/classify-user-intent")
async def classify_user_intent(request: ClassifyUserIntentRequest):
    """
    Beta: Classify user query as pure-chat or mixed (edits to open Word doc).
    Uses Gemini 2.5 Flash for fast routing. Context: chat/edit prompt summaries, user query, document title, cursor selection.
    """
    if not VERTEXAI_AVAILABLE:
        raise HTTPException(status_code=503, detail="Lexie service unavailable")
    try:
        result = await run_in_threadpool(
            classify_user_intent_for_routing,
            request.user_query,
            request.document_title or "",
            request.cursor_selection or "",
            request.domain_use_case or "general",
        )
        logger.info(f'nugget has classified intent: {result}')
        return result
    except Exception as e:
        logger.warning(f"Classify user intent failed: {e}, returning pure-chat")
        return {"intent": "pure-chat"}


@app.post("/agent-postprocess")
async def agent_postprocess(request: AgentPostprocessRequest):
    """
    Post-process agent (mixed) AI output for inline tracked-change formatting in the chat UI.
    Parses <ID><delete></delete>, <ID><modified>...</modified>, <preceding_ID><insertion>...</insertion>,
    and for modifications runs diff-match-patch. Returns cards and display_segments so the frontend
    can render the message with red strikethrough (deletions) and blue underline (insertions) inline.
    
    Optional fingerprinting support (Phase 1):
    - Set validate_hashes=true to validate paragraph hashes before processing
    - Provide base_state from /edit-lexie response for validation
    - Response includes hash_validation with per-paragraph results
    """
    try:
        from diff_agent_mode import (
            build_tracked_change_cards,
            build_display_segments,
            normalize_paragraph_map,
            validate_paragraph_map_hashes,
        )

        # Normalize payload in shared diff_agent_mode path (scope requested by product)
        paragraph_map, paragraph_hashes = normalize_paragraph_map(request.paragraph_map)

        # Hash validation if enabled (implemented via diff_agent_mode helper)
        hash_validation = None
        if request.validate_hashes and (paragraph_hashes or request.base_state):
            hash_validation = validate_paragraph_map_hashes(
                paragraph_text_map=paragraph_map,
                paragraph_hash_map=paragraph_hashes,
                base_state=request.base_state,
            )

            mismatched = hash_validation.get("mismatched_paragraphs", [])
            if mismatched:
                logger.warning(
                    f"agent_postprocess: {len(mismatched)} paragraph(s) have hash mismatches: {mismatched}"
                )
        
        cards = build_tracked_change_cards(
            message_text=request.message_text,
            paragraph_map=paragraph_map,
        )
        display_segments = build_display_segments(
            message_text=request.message_text,
            paragraph_map=paragraph_map,
        )
        
        response = {"cards": cards, "display_segments": display_segments}
        
        # Include hash validation if performed
        if hash_validation is not None:
            response["hash_validation"] = hash_validation
        
        return response
        
    except Exception as e:
        logger.exception("agent_postprocess failed: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/chat/generate-title")
async def generate_chat_title(request: GenerateTitleRequest):
    """
    Generate a short title for a chat from the first user query and model response.
    Uses Replicate openai/gpt-5-nano. Returns plain title only.
    """
    global _replicate_title_last_start
    logger.info(
        "generate_chat_title called",
        extra={
            "user_query_len": len(request.user_query or ""),
            "model_response_len": len(request.model_response or ""),
        },
    )
    REPLICATE_API_TOKEN = os.getenv("REPLICATE_API_TOKEN")
    if not REPLICATE_API_TOKEN:
        logger.error("generate_chat_title: REPLICATE_API_TOKEN not set")
        raise HTTPException(
            status_code=503,
            detail="Replicate API token not configured. Set REPLICATE_API_TOKEN in environment.",
        )
    # Truncate long responses to avoid token limits (first exchange is enough for a title)
    max_response_chars = 4000
    user_query = (request.user_query or "")[:max_response_chars]
    model_response = (request.model_response or "")[:max_response_chars]
    prompt_text = f"User: {user_query}\n\nAssistant: {model_response}"

    def run_replicate_title():
        os.environ["REPLICATE_API_TOKEN"] = REPLICATE_API_TOKEN
        logger.info("generate_chat_title: calling Replicate", extra={"model": REPLICATE_TITLE_MODEL, "prompt_len": len(prompt_text)})
        output = replicate.run(
            REPLICATE_TITLE_MODEL,
            input={
                "system_prompt": CHAT_TITLE_SYSTEM_PROMPT,
                "prompt": prompt_text,
                "verbosity": "low",
                "reasoning_effort": "minimal",
                "max_completion_tokens": 80,
            },
        )
        output_type = type(output).__name__
        logger.info("generate_chat_title: Replicate returned", extra={"output_type": output_type})
        # replicate.run returns an iterator of strings for this model
        if hasattr(output, "__iter__") and not isinstance(output, str):
            title_result = "".join(output).strip()
            logger.info("generate_chat_title: joined iterator", extra={"title_len": len(title_result), "title_preview": (title_result or "")[:100]})
            return title_result
        title_result = (output or "").strip()
        logger.info("generate_chat_title: string output", extra={"title_len": len(title_result), "title_preview": (title_result or "")[:100]})
        return title_result

    def _is_rate_limit_error(e: Exception) -> bool:
        """Replicate returns 429 when throttled; message may say 'less than $5' even if balance is higher (cached/delayed)."""
        if e is None:
            return False
        err_str = str(e).lower()
        if "429" in err_str or "throttl" in err_str:
            return True
        return getattr(e, "status", None) == 429

    # Semi-gate: space out Replicate title calls so we don't hit burst limit (e.g. multiple chats at once)
    async with _replicate_title_lock:
        now = time.monotonic()
        wait_for = max(0.0, REPLICATE_TITLE_GATE_SECONDS - (now - _replicate_title_last_start))
    if wait_for > 0:
        logger.debug("generate_chat_title: gate wait %.2fs", wait_for)
        await asyncio.sleep(wait_for)
    async with _replicate_title_lock:
        _replicate_title_last_start = time.monotonic()

    title = None
    try:
        title = await run_in_threadpool(run_replicate_title)
    except Exception as e:
        if _is_rate_limit_error(e):
            # Replicate throttle: "resets in ~10s". Wait then retry once.
            wait_seconds = 12
            logger.warning(
                "generate_chat_title: rate limited (429), retrying after %ss",
                wait_seconds,
                extra={"detail": str(e)[:200]},
            )
            await asyncio.sleep(wait_seconds)
            try:
                title = await run_in_threadpool(run_replicate_title)
            except Exception as retry_e:
                logger.error(f"Chat title generation failed on retry: {retry_e}", exc_info=True)
        else:
            logger.error(f"Chat title generation failed: {e}", exc_info=True)

    if not title:
        words = (request.user_query or "").split()[:6]
        title = " ".join(words) or "New Chat"
        logger.info("generate_chat_title: using fallback title", extra={"title": title})
    else:
        logger.info("generate_chat_title: returning title", extra={"title": title})
    return {"title": title}


# Chat service endpoints (for temporary solution)
@app.post("/chat/process-document")
async def process_document(request: DocumentContextRequest):
    """
    Process raw document content from frontend
    Applies structure tagging and sanitization
    
    Business logic: Decides whether to use selection or full document content
    (selection takes priority if it has non-empty text)
    """
    if not CHAT_SERVICE_MODULES_AVAILABLE:
        raise HTTPException(status_code=503, detail="Chat service modules unavailable")
    
    try:
        has_tracked = bool(getattr(request, "raw_content_cleaned", None) and getattr(request, "raw_content_accepted", None))
        logger.info("Processing document content", {
            "document_id": request.document_id,
            "content_length": len(request.raw_content) if request.raw_content else 0,
            "has_structure": request.structure is not None,
            "title": request.title,
            "has_tracked_changes": has_tracked,
        })
        options = {**(request.options or {}), "skipStructureTagging": True}
        result = DocumentProcessor.process_document_content(
            raw_content=request.raw_content,
            structure=request.structure,
            title=request.title,
            options=options,
            raw_content_cleaned=getattr(request, "raw_content_cleaned", None),
            raw_content_accepted=getattr(request, "raw_content_accepted", None),
        )
        if result.get("has_tracked_changes"):
            return {
                "content_cleaned": result["content_cleaned"],
                "content_accepted": result["content_accepted"],
                "title": result["title"],
                "processed": result["processed"],
                "has_tracked_changes": True,
            }
        return {
            "content": result["content"],
            "title": result["title"],
            "processed": result["processed"],
            "original_length": result.get("original_length", 0),
            "processed_length": result.get("processed_length", 0),
        }
    except Exception as e:
        logger.error(f"Document processing failed: {e}", exc_info=True)
        status_code, detail = get_http_error_for_exception(e)
        raise HTTPException(status_code=status_code, detail=detail)

@app.post("/chat/extract-tracked-change-versions")
async def extract_tracked_change_versions_endpoint(request: OoxmlTrackedChangesRequest):
    """Parse Word body OOXML and return original (reject all) and modified (accept all) text. Chat only."""
    if not CHAT_SERVICE_MODULES_AVAILABLE:
        raise HTTPException(status_code=503, detail="Chat service modules unavailable")
    try:
        ooxml = (request.ooxml or "").strip()
        if not ooxml:
            return {"cleaned_text": "", "accepted_text": "", "has_revisions": False, "error": "Missing ooxml"}
        cleaned_text, accepted_text, has_revisions = extract_tracked_change_versions(ooxml)
        if cleaned_text is None:
            return {"cleaned_text": "", "accepted_text": "", "has_revisions": False, "error": "Failed to parse OOXML"}
        return {"cleaned_text": cleaned_text or "", "accepted_text": accepted_text or "", "has_revisions": has_revisions}
    except Exception as e:
        logger.error(f"Extract tracked change versions failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/chat/prepare-messages")
async def prepare_messages(request: MessagePreparationRequest):
    """
    Prepare messages for AI API call
    Handles message assembly, filtering, and token truncation
    """
    if not CHAT_SERVICE_MODULES_AVAILABLE:
        raise HTTPException(status_code=503, detail="Chat service modules unavailable")
    
    try:
        logger.info("Preparing messages for AI", {
            "conversation_count": len(request.conversation_messages),
            "has_document": request.document_content is not None,
            "context_count": len(request.context_messages) if request.context_messages else 0,
            "max_tokens": request.max_tokens
        })
        
        prepared_messages = MessagePreparer.prepare_messages_for_ai(
            conversation_messages=request.conversation_messages,
            document_content=request.document_content,
            document_title=request.document_title,
            context_messages=request.context_messages,
            shortcut_prompt=request.shortcut_prompt,
            user_message_text=request.user_message_text,
            prompt_content_for_ai=request.prompt_content_for_ai,
            max_tokens=request.max_tokens,
            document_cleaned=request.document_cleaned,
            document_accepted=request.document_accepted,
        )
        
        from services.chat.token_manager import TokenManager
        return {
            "messages": prepared_messages,
            "token_count": TokenManager.count_message_tokens(prepared_messages),
            "original_count": len(request.conversation_messages),
            "prepared_count": len(prepared_messages)
        }
    except Exception as e:
        logger.error(f"Message preparation failed: {e}", exc_info=True)
        status_code, detail = get_http_error_for_exception(e)
        raise HTTPException(status_code=status_code, detail=detail)

@app.post("/chat/assemble-context")
async def assemble_context(request: ContextAssemblyRequest):
    """
    Assemble document context from RAG and ADI documents
    """
    if not CHAT_SERVICE_MODULES_AVAILABLE:
        raise HTTPException(status_code=503, detail="Chat service modules unavailable")
    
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
        status_code, detail = get_http_error_for_exception(e)
        raise HTTPException(status_code=status_code, detail=detail)

@app.post("/edit-lexie")
async def edit_lexie(http_request: Request, request: EditRequest, stream: bool = Query(None, description="Enable/disable streaming responses (default: True)")):
    """
    Edit text with Lexie AI
    
    Optional fingerprinting support (Phase 1):
    - Set enable_fingerprinting=true to get base_state in response
    - Provide paragraph_map with paragraph IDs and text for conflict detection
    - Response includes suggestion_id and base_state for later validation
    """
    if not VERTEXAI_AVAILABLE:
        raise HTTPException(status_code=503, detail="Lexie service unavailable")
    
    try:
        from shared.utils.text_processor import build_editor_prompt, strip_selection_edit_delimiters
        
        # Import fingerprinting utilities if enabled
        base_state = None
        suggestion_id = None
        if request.enable_fingerprinting and request.paragraph_map:
            from shared.utils.fingerprint import create_document_base_state
            
            # Extract text from paragraph_map (handles both formats)
            paragraph_text_map = {}
            for para_id, value in request.paragraph_map.items():
                if isinstance(value, dict):
                    paragraph_text_map[para_id] = value.get("text", "")
                else:
                    paragraph_text_map[para_id] = str(value)
            
            base_state = create_document_base_state(
                paragraph_map=paragraph_text_map,
                doc_version=request.doc_version or 1,
            )
            suggestion_id = base_state["suggestion_id"]
            logger.info(f"Edit: Fingerprinting enabled - suggestion_id={suggestion_id}, paragraphs={len(paragraph_text_map)}")
        
        if request.prompt:
            final_prompt = request.prompt
            logger.info("Using pre-built prompt")
        elif request.document_content or request.use_insertion_point:
            prompt_result = build_editor_prompt(
                template=request.template or "improve",
                custom_instructions=request.custom_instructions or "",
                document_content=request.document_content or "",
                attached_doc_context=request.attached_doc_context,
                use_insertion_point=request.use_insertion_point or False
            )
            final_prompt = prompt_result["prompt"]
            logger.info("nugget final prompt: ", final_prompt);
            logger.info(f"Built prompt from components - template: {request.template}, prompt length: {len(final_prompt)}")
        else:
            raise HTTPException(status_code=422, detail="Either 'prompt' or component fields (document_content, template, etc.) must be provided")
        
        use_streaming = stream if stream is not None else True
        resolved_model = _resolve_model(request.model)
        logger.info(f"Edit request - model: {resolved_model}, domain: {request.domain_use_case}, stream: {use_streaming}")
        
        user_memories_list = prepare_user_memories_for_model(request.user_memories, None)
        personalization_prompt = request.personalization_prompt or ""
        if user_memories_list:
            logger.info(f"Edit: Using {len(user_memories_list)} user memory lines for model context")
        if personalization_prompt:
            logger.info("Edit: Using personalization context")

        if use_streaming:
            # When the client disconnects (e.g. user clicks stop), stop pulling from Vertex to save tokens
            cancelled = threading.Event()
            q = Queue()

            def stream_to_queue():
                try:
                    stream_generator = edit_vertexai_stream(
                        final_prompt,
                        model=resolved_model,
                        domain_use_case=request.domain_use_case,
                        user_memories=user_memories_list,
                        personalization_prompt=personalization_prompt or None,
                        party_favorable_context=request.party_favorable_context,
                    )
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
                        if final_text:
                            final_text = strip_selection_edit_delimiters(final_text)
                            if MARKDOWN_AVAILABLE and detect_markdown(final_text):
                                logger.info("Processing markdown in final streaming chunk")
                                final_text = process_ai_output(final_text, "text")
                            chunk_data['content'] = final_text
                            chunk_data['response'] = final_text
                        # Include fingerprinting data in final chunk if enabled
                        if base_state and suggestion_id:
                            chunk_data['suggestion_id'] = suggestion_id
                            chunk_data['base_state'] = base_state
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
            # Non-streaming: run Vertex in thread pool so other requests can run concurrently
            async with http_request.app.state.vertex_semaphore:
                result = await run_in_threadpool(
                    edit_vertexai,
                    final_prompt,
                    model=resolved_model,
                    domain_use_case=request.domain_use_case,
                    user_memories=user_memories_list,
                    personalization_prompt=personalization_prompt or None,
                    party_favorable_context=request.party_favorable_context,
                )
            
            if result:
                result = strip_selection_edit_delimiters(result)
            if result and MARKDOWN_AVAILABLE and detect_markdown(result):
                logger.info("Processing markdown in AI output")
                processed_result = process_ai_output(result, "text")
                response_data = {"response": processed_result}
            else:
                response_data = {"response": result}
            
            # Include fingerprinting data if enabled
            if base_state and suggestion_id:
                response_data["suggestion_id"] = suggestion_id
                response_data["base_state"] = base_state
            
            return response_data

    except Exception as e:
        logger.error(f"Edit generation failed: {e}", exc_info=True)
        status_code, detail = get_http_error_for_exception(e)
        raise HTTPException(status_code=status_code, detail=detail)


# ============================================================================
# Suggestion Validation Endpoint (Phase 1: Conflict Detection)
# ============================================================================

class ValidateSuggestionRequest(BaseModel):
    """Request to validate a suggestion before application."""
    suggestion_id: str
    base_state: Dict[str, Any]  # DocumentBaseState from /edit-lexie response
    current_paragraphs: List[Dict[str, Any]]  # [{id, hash, text?}]
    cards: Optional[List[Dict[str, Any]]] = None  # Tracked change cards to validate
    strict_mode: bool = False  # If true, any hash mismatch is a conflict


@app.post("/validate-suggestion")
async def validate_suggestion(request: ValidateSuggestionRequest):
    """
    Legacy helper endpoint for suggestion-state validation.

    NOTE:
    Primary chatbot integration path for Phase 1 is:
    AgentPostprocessRequest -> /agent-postprocess -> diff_agent_mode.py

    This endpoint is retained for backward compatibility and may be deprecated
    after all clients migrate to the primary chatbot path.
    """
    try:
        from shared.utils.fingerprint import (
            is_base_state_expired,
            extract_paragraph_hashes,
            compare_paragraph_hashes,
            compute_paragraph_hash,
        )
        from shared.utils.fuzzy_matcher import (
            FuzzyMatcher,
            CandidateParagraph,
            batch_match_paragraphs,
            get_conflict_type_from_match,
        )
        from shared.models.fingerprint import ConflictType, ResolutionOption
        
        logger.info(f"Validating suggestion: {request.suggestion_id}")
        
        # Check if base state is expired
        if is_base_state_expired(request.base_state):
            logger.info(f"Suggestion {request.suggestion_id} has expired")
            return {
                "status": "expired",
                "is_stale": True,
                "suggestion_id": request.suggestion_id,
                "message": "Suggestion has expired. Please regenerate.",
                "can_force_apply": False,
            }
        
        # Build current paragraph map and hashes
        current_paragraph_map = {}
        current_hashes = {}
        for para in request.current_paragraphs:
            para_id = para.get("id")
            para_text = para.get("text", "")
            para_hash = para.get("hash") or compute_paragraph_hash(para_text)
            current_paragraph_map[para_id] = para_text
            current_hashes[para_id] = para_hash
        
        # Extract base hashes
        base_hashes = extract_paragraph_hashes(request.base_state)
        
        # Quick hash comparison
        hash_comparison = compare_paragraph_hashes(base_hashes, current_hashes)
        
        # If all match, suggestion is valid
        if hash_comparison["all_match"]:
            logger.info(f"Suggestion {request.suggestion_id} is valid - all hashes match")
            
            # Build remapped cards (no changes needed)
            remapped_cards = []
            if request.cards:
                for card in request.cards:
                    remapped_cards.append({
                        "paragraph_id": card.get("paragraph_id"),
                        "remapped_to": None,
                        "operation": card.get("operation"),
                        "remap_status": "exact_match",
                        "confidence": 1.0,
                    })
            
            return {
                "status": "valid",
                "is_stale": False,
                "suggestion_id": request.suggestion_id,
                "remapped_cards": remapped_cards,
                "hash_comparison": hash_comparison,
                "message": "Suggestion is valid and can be applied.",
                "can_force_apply": True,
            }
        
        # Some paragraphs changed - use fuzzy matching if not in strict mode
        if request.strict_mode:
            # Strict mode: any change is a conflict
            conflicts = []
            for para_id in hash_comparison["modified"]:
                conflicts.append({
                    "paragraph_id": para_id,
                    "conflict_type": ConflictType.MAJOR_EDIT.value,
                    "message": f"Paragraph '{para_id}' was modified since suggestion was generated",
                    "resolution_options": [
                        ResolutionOption.REGENERATE.value,
                        ResolutionOption.APPLY_ANYWAY.value,
                        ResolutionOption.CANCEL.value,
                    ],
                })
            
            for para_id in hash_comparison["deleted"]:
                conflicts.append({
                    "paragraph_id": para_id,
                    "conflict_type": ConflictType.PARAGRAPH_DELETED.value,
                    "message": f"Paragraph '{para_id}' was deleted",
                    "resolution_options": [
                        ResolutionOption.REGENERATE.value,
                        ResolutionOption.CANCEL.value,
                    ],
                })
            
            return {
                "status": "conflict",
                "is_stale": True,
                "suggestion_id": request.suggestion_id,
                "conflicts": conflicts,
                "hash_comparison": hash_comparison,
                "message": f"Document changed: {len(conflicts)} conflict(s) detected.",
                "can_force_apply": len(hash_comparison["deleted"]) == 0,
            }
        
        # Non-strict mode: try fuzzy matching for modified paragraphs
        base_paragraphs = request.base_state.get("paragraphs", [])
        match_results = batch_match_paragraphs(
            base_paragraphs=base_paragraphs,
            current_paragraphs=current_paragraph_map,
            threshold=0.85,
        )
        
        # Analyze match results and build response
        conflicts = []
        remapped_cards = []
        has_unresolvable = False
        
        for base_para in base_paragraphs:
            para_id = base_para.get("id")
            match_result = match_results.get(para_id)
            
            if not match_result:
                continue
            
            conflict_type = get_conflict_type_from_match(match_result, para_id)
            
            if conflict_type == ConflictType.NONE.value:
                # Exact match - no conflict
                if request.cards:
                    matching_card = next(
                        (c for c in request.cards if c.get("paragraph_id") == para_id),
                        None
                    )
                    if matching_card:
                        remapped_cards.append({
                            "paragraph_id": para_id,
                            "remapped_to": None,
                            "operation": matching_card.get("operation"),
                            "remap_status": "exact_match",
                            "confidence": 1.0,
                        })
            
            elif conflict_type == ConflictType.MINOR_EDIT.value:
                # Minor edit - can auto-remap
                if request.cards:
                    matching_card = next(
                        (c for c in request.cards if c.get("paragraph_id") == para_id),
                        None
                    )
                    if matching_card:
                        remapped_cards.append({
                            "paragraph_id": para_id,
                            "remapped_to": match_result.matched_id if match_result.matched_id != para_id else None,
                            "operation": matching_card.get("operation"),
                            "remap_status": "fuzzy_match",
                            "confidence": match_result.confidence,
                            "warning": f"Paragraph slightly modified ({match_result.similarity:.1%} similar)",
                        })
            
            elif conflict_type == ConflictType.PARAGRAPH_MOVED.value:
                # Paragraph moved - can remap with warning
                if request.cards:
                    matching_card = next(
                        (c for c in request.cards if c.get("paragraph_id") == para_id),
                        None
                    )
                    if matching_card:
                        remapped_cards.append({
                            "paragraph_id": para_id,
                            "remapped_to": match_result.matched_id,
                            "operation": matching_card.get("operation"),
                            "remap_status": "positional_match",
                            "confidence": match_result.confidence,
                            "warning": f"Paragraph moved to '{match_result.matched_id}'",
                        })
            
            elif conflict_type in [ConflictType.MAJOR_EDIT.value, ConflictType.CONTENT_REPLACED.value]:
                # Major edit - needs user decision
                base_text = base_para.get("text", "")
                current_text = current_paragraph_map.get(match_result.matched_id, "") if match_result.matched else ""
                
                conflicts.append({
                    "paragraph_id": para_id,
                    "conflict_type": conflict_type,
                    "similarity": match_result.similarity,
                    "base_text": base_text[:200] + "..." if len(base_text) > 200 else base_text,
                    "current_text": current_text[:200] + "..." if len(current_text) > 200 else current_text,
                    "matched_paragraph_id": match_result.matched_id,
                    "message": f"Paragraph significantly modified ({match_result.similarity:.1%} similar)",
                    "resolution_options": [
                        ResolutionOption.APPLY_ANYWAY.value,
                        ResolutionOption.REGENERATE.value,
                        ResolutionOption.SKIP.value,
                    ],
                })
            
            elif conflict_type == ConflictType.PARAGRAPH_DELETED.value:
                # Paragraph deleted - cannot apply
                has_unresolvable = True
                conflicts.append({
                    "paragraph_id": para_id,
                    "conflict_type": conflict_type,
                    "base_text": base_para.get("text", "")[:200],
                    "message": f"Paragraph '{para_id}' no longer exists",
                    "resolution_options": [
                        ResolutionOption.REGENERATE.value,
                        ResolutionOption.SKIP.value,
                    ],
                })
        
        # Determine final status
        if conflicts:
            return {
                "status": "conflict",
                "is_stale": True,
                "suggestion_id": request.suggestion_id,
                "remapped_cards": remapped_cards if remapped_cards else None,
                "conflicts": conflicts,
                "hash_comparison": hash_comparison,
                "message": f"Document changed: {len(conflicts)} conflict(s) need attention.",
                "can_force_apply": not has_unresolvable,
            }
        else:
            return {
                "status": "valid",
                "is_stale": len(hash_comparison["modified"]) > 0,
                "suggestion_id": request.suggestion_id,
                "remapped_cards": remapped_cards,
                "hash_comparison": hash_comparison,
                "message": "Suggestion can be applied (minor changes auto-remapped).",
                "can_force_apply": True,
            }
    
    except Exception as e:
        logger.error(f"Suggestion validation failed: {e}", exc_info=True)
        return {
            "status": "error",
            "is_stale": True,
            "suggestion_id": request.suggestion_id,
            "message": f"Validation failed: {str(e)}",
            "can_force_apply": False,
        }
    
class PromptRefinementRequest(BaseModel):
    prompt: str
    
@app.post("/refine-prompt")
async def refine_prompt(http_request: Request, request: PromptRefinementRequest):
    """
    Refine a user prompt using Vertex AI with Gemini 3.1 Pro at 0.7 temperature.
    """
    try:
        logger.info(f"Backend: refine-prompt endpoint received. Original prompt (first 200 chars): {request.prompt[:200]}...")
        
        async with http_request.app.state.vertex_semaphore:
            result = await run_in_threadpool(refine_prompt_vertexai, request.prompt)
        logger.info(f"Backend: Prompt refinement successful. Result length: {len(result)}")
        return {"refined_prompt": result}
    except Exception as e:
        logger.error(f"Prompt refinement failed: {e}", exc_info=True)
        status_code, detail = get_http_error_for_exception(e)
        raise HTTPException(status_code=status_code, detail=detail)

class DefinitionsCheckRequest(BaseModel):
    document_text: str

@app.post("/check-definitions")
async def check_definitions(http_request: Request, request: DefinitionsCheckRequest):
    """
    Check definitions in a document using Vertex AI.
    """
    try:
        logger.info(f"Backend: check-definitions endpoint received. Doc length: {len(request.document_text)}")
        
        async with http_request.app.state.vertex_semaphore:
            result = await run_in_threadpool(check_definitions_vertexai, request.document_text)

        import json
        parsed_result = json.loads(result) if isinstance(result, str) else result
        required_keys = {"definedTerms", "unusedDefinedTerms", "undefinedTerms"}
        if not isinstance(parsed_result, dict) or not required_keys.issubset(set(parsed_result.keys())):
            raise RuntimeError("Definitions analysis did not complete successfully.")

        logger.info(f"Backend: Definitions check successful. Result length: {len(result) if isinstance(result, str) else len(json.dumps(parsed_result))}")
        return {"analysis": parsed_result}
    except Exception as e:
        logger.error(f"Definitions check failed: {e}", exc_info=True)
        status_code, detail = get_http_error_for_exception(e)
        raise HTTPException(status_code=status_code, detail=detail)


class GrammarCheckRequest(BaseModel):
    document_text: str


@app.post("/check-grammar")
async def check_grammar(http_request: Request, request: GrammarCheckRequest):
    """
    Check grammar, spelling, and syntax in a document using Vertex AI.
    """
    try:
        logger.info(f"Backend: check-grammar endpoint received. Doc length: {len(request.document_text)}")
        async with http_request.app.state.vertex_semaphore:
            result = await run_in_threadpool(check_grammar_vertexai, request.document_text)
        logger.info(f"Backend: Grammar check successful. Result length: {len(result)}")
        return {"analysis": result}
    except Exception as e:
        logger.error(f"Grammar check failed: {e}", exc_info=True)
        status_code, detail = get_http_error_for_exception(e)
        raise HTTPException(status_code=status_code, detail=detail)


class ReferencesCheckRequest(BaseModel):
    document_text: str


class LegalCheckRequest(BaseModel):
    document_text: str


class SectionDetectionRequest(BaseModel):
    document_text: str
    paragraphs: list[str]

class CategorizeUsagesRequest(BaseModel):
    term: str
    usages: list[dict]
    document_text: str

@app.post("/categorize-usages")
async def categorize_usages(http_request: Request, request: CategorizeUsagesRequest):
    """
    Categorize term usages that couldn't be matched to sections using AI.
    """
    try:
        logger.info(f"Backend: categorize-usages endpoint received. Term: {request.term}, Usages: {len(request.usages)}")
        
        async with http_request.app.state.vertex_semaphore:
            result = await run_in_threadpool(
                categorize_uncategorized_usages_vertexai,
                request.term,
                request.usages,
                request.document_text,
            )
        logger.info(f"Backend: Categorization successful. Result length: {len(result)}")
        
        # Parse the JSON string result
        import json
        parsed_result = json.loads(result) if isinstance(result, str) else result
        # Ensure we return the categories in the expected format
        if isinstance(parsed_result, dict) and "categories" in parsed_result:
            return parsed_result
        else:
            return {"categories": []}
    except Exception as e:
        logger.error(f"Categorization failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Categorization failed: {e}")

@app.post("/detect-sections")
async def detect_sections(http_request: Request, request: SectionDetectionRequest):
    """
    Detect document sections using Vertex AI when headings are not available.
    """
    try:
        logger.info(f"Backend: detect-sections endpoint received. Doc length: {len(request.document_text)}, Paragraphs: {len(request.paragraphs)}")
        
        async with http_request.app.state.vertex_semaphore:
            result = await run_in_threadpool(
                detect_sections_vertexai,
                request.document_text,
                request.paragraphs,
            )
        logger.info(f"Backend: Section detection successful. Result length: {len(result)}")
        
        # Parse the JSON string result
        import json
        parsed_result = json.loads(result) if isinstance(result, str) else result
        # Ensure we return the sections in the expected format
        if isinstance(parsed_result, dict) and "sections" in parsed_result:
            return parsed_result
        else:
            return {"sections": []}
    except Exception as e:
        logger.error(f"Section detection failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Section detection failed: {e}")

class HeadingDetectionRequest(BaseModel):
    document_text: str
    paragraphs: list[str]

@app.post("/detect-headings")
async def detect_headings(http_request: Request, request: HeadingDetectionRequest):
    """
    Detect headings in a document using Vertex AI when no heading styles are applied.
    """
    try:
        logger.info(f"Backend: detect-headings endpoint received. Doc length: {len(request.document_text)}, Paragraphs: {len(request.paragraphs)}")
        
        async with http_request.app.state.vertex_semaphore:
            result = await run_in_threadpool(
                detect_headings_vertexai,
                request.document_text,
                request.paragraphs,
            )
        logger.info(f"Backend: Heading detection successful. Result length: {len(result)}")
        
        import json
        parsed_result = json.loads(result) if isinstance(result, str) else result
        if isinstance(parsed_result, dict) and "headings" in parsed_result:
            return parsed_result
        else:
            return {"headings": []}
    except Exception as e:
        logger.error(f"Heading detection failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Heading detection failed: {e}")

@app.post("/check-references")
async def check_references(http_request: Request, request: ReferencesCheckRequest):
    """
    Check cross-references in a document using Vertex AI.
    """
    try:
        logger.info(f"Backend: check-references endpoint received. Doc length: {len(request.document_text)}")
        
        async with http_request.app.state.vertex_semaphore:
            result = await run_in_threadpool(check_references_vertexai, request.document_text)

        import json
        parsed_result = json.loads(result) if isinstance(result, str) else result
        required_keys = {"mistakenCrossReferences", "nonExistentClauseReferences", "manualTextCrossReferences"}
        if not isinstance(parsed_result, dict) or not required_keys.issubset(set(parsed_result.keys())):
            raise RuntimeError("Reference analysis did not complete successfully.")

        logger.info(f"Backend: Reference check successful. Result length: {len(result) if isinstance(result, str) else len(json.dumps(parsed_result))}")
        return {"analysis": parsed_result}
    except Exception as e:
        logger.error(f"Reference check failed: {e}", exc_info=True)
        status_code, detail = get_http_error_for_exception(e)
        raise HTTPException(status_code=status_code, detail=detail)


@app.post("/check-legal")
async def check_legal(http_request: Request, request: LegalCheckRequest):
    """
    Check legislation/statutes/points of law (legal correctness) in a document using Vertex AI with Google Search.
    Uses Gemini 3.1 Pro and does not auto-run; run only when the user clicks.
    """
    try:
        logger.info(f"Backend: check-legal endpoint received. Doc length: {len(request.document_text)}")
        async with http_request.app.state.vertex_semaphore:
            result = await run_in_threadpool(check_legal_vertexai, request.document_text)
        logger.info(f"Backend: Legal check successful. Result length: {len(result)}")
        return {"analysis": result}
    except Exception as e:
        logger.error(f"Legal check failed: {e}", exc_info=True)
        status_code, detail = get_http_error_for_exception(e)
        raise HTTPException(status_code=status_code, detail=detail)


class CitationScanRequest(BaseModel):
    footnotes: list


@app.post("/check-citations")
async def check_citations(http_request: Request, request: CitationScanRequest):
    """
    Scan footnotes for SAL citation conformance using Vertex AI with Google Search.
    """
    try:
        footnotes_text = "\n\n".join(
            f"[Footnote {fn.get('number', i+1)}]: {fn.get('text', '')}"
            for i, fn in enumerate(request.footnotes)
        )
        logger.info(f"Backend: check-citations endpoint received. {len(request.footnotes)} footnotes, text length: {len(footnotes_text)}")
        async with http_request.app.state.vertex_semaphore:
            result = await run_in_threadpool(check_citations_vertexai, footnotes_text)
        logger.info(f"Backend: Citation scan successful. Result length: {len(result)}")
        return {"analysis": result}
    except Exception as e:
        logger.error(f"Citation scan failed: {e}", exc_info=True)
        status_code, detail = get_http_error_for_exception(e)
        raise HTTPException(status_code=status_code, detail=detail)


class CitationFormatRequest(BaseModel):
    raw_text: str
    override_type: Optional[str] = None


class BuildCitationPreviewRequest(BaseModel):
    type: str
    fields: Optional[Dict] = None


@app.post("/build-citation-preview")
async def build_citation_preview(request: BuildCitationPreviewRequest):
    """
    Build a formatted citation string from type and fields (SAL Style Guide 2021).
    Used for live preview when user edits citation fields.
    """
    try:
        from shared.utils.citation_builder import build_citation_from_fields
        formatted = build_citation_from_fields(
            citation_type=request.type or "",
            fields=request.fields or {},
        )
        return {"formatted_citation": formatted}
    except Exception as e:
        logger.error(f"Build citation preview failed: {e}", exc_info=True)
        status_code, detail = get_http_error_for_exception(e)
        raise HTTPException(status_code=status_code, detail=str(detail))


@app.post("/format-citation")
async def format_citation(http_request: Request, request: CitationFormatRequest):
    """
    Auto-classify and format a single citation from raw text using Vertex AI.
    """
    try:
        logger.info(f"Backend: format-citation endpoint received. Text length: {len(request.raw_text)}, override: {request.override_type}")
        async with http_request.app.state.vertex_semaphore:
            result = await run_in_threadpool(
                format_citation_vertexai, request.raw_text, request.override_type
            )
        logger.info(f"Backend: Citation format successful. Result length: {len(result)}")
        return {"result": result}
    except Exception as e:
        logger.error(f"Citation format failed: {e}", exc_info=True)
        status_code, detail = get_http_error_for_exception(e)
        raise HTTPException(status_code=status_code, detail=detail)


@app.post("/process-markdown")
async def process_markdown(request: MarkdownProcessRequest):
    """Process markdown text"""
    if not MARKDOWN_AVAILABLE:
        raise HTTPException(status_code=503, detail="Markdown processing service unavailable")
    
    try:
        if not request.text:
            raise HTTPException(status_code=400, detail="No text provided")
        
        result = process_ai_output(request.text, request.output_format)
        return {"response": result, "format": request.output_format}

    except Exception as e:
        logger.error(f"Markdown processing failed: {e}")
        raise HTTPException(status_code=500, detail=f"Markdown processing failed: {e}")

@app.post("/calculate-text-changes")
async def calculate_text_changes(request: TextChangeCalculationRequest):
    """
    Calculate text changes between original and processed text
    
    This endpoint handles:
    - Text normalization and cleaning
    - Tag stripping from AI-processed text
    - Diff calculation using diff-match-patch algorithm
    - Diff splitting and chunking for Word API compliance (254-char limit)
    
    The actual application of changes to Word documents happens in the frontend
    using Word.js APIs, as those require Office Add-in context.
    """
    try:
        from services.text_calculation.calculator import get_calculator
        
        calculator = get_calculator()
        
        result = calculator.calculate_diffs(
            original_text=request.original_text,
            processed_text=request.processed_text,
            run_boundaries=request.run_boundaries
        )
        
        logger.info(f"Calculated {len(result['operations'])} text change operations")
        return result
        
    except Exception as e:
        logger.error(f"Text change calculation failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Text change calculation failed: {e}")


from services.ipos.classification import (
    extract_specifications_from_email,
    direct_matching,
    phase_three_handle_no_matches,
)

@app.post("/api/specs-extraction")
@app.get("/api/specs-extraction")
async def api_specs_extraction(request: Request):
    if request.method != "POST":
        return JSONResponse(content={"error": "POST required"}, status_code=405)
    try:
        body = await request.json()
        content = (body.get("content") or "").strip()
        if not content:
            return JSONResponse(content={"error": "Missing content"}, status_code=400)
        specs = extract_specifications_from_email(content)
        return JSONResponse(content={"specs": specs})
    except Exception as e:
        logger.error(f"Specifications extraction failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/direct-matching")
@app.get("/api/direct-matching")
async def api_direct_matching(request: Request):
    if request.method != "POST":
        return JSONResponse(content={"error": "POST required"}, status_code=405)
    try:
        body = await request.json()
        all_specs = body.get("all_specs") or []
        database = body.get("database") or "IPOS"
        if not all_specs:
            return JSONResponse(content={"error": "No specs"}, status_code=400)
        grouped_specs, non_preapproved = direct_matching(all_specs, services_state["supabase"])
        return JSONResponse(content={"grouped_specs": grouped_specs, "specs": non_preapproved})
    except Exception as e:
        logger.error(f"Direct matching failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/similarity")
@app.get("/api/similarity")
async def api_similarity(request: Request):
    if request.method != "POST":
        return JSONResponse(content={"error": "POST required"}, status_code=405)
    try:
        body = await request.json()
        not_approved = body.get("not_approved") or []
        database = body.get("database") or "IPOS"

        if not not_approved:
            return JSONResponse(content={"error": "Missing specifications"}, status_code=400)

        suggestions = {spec: [] for spec in not_approved}
        needs_drafting = []

        model = SentenceTransformer("all-MiniLM-L6-v2")
        supabase: Client = services_state["supabase"]
        embeddings = model.encode(not_approved, normalize_embeddings=True).tolist()

        for spec, emb in zip(not_approved, embeddings):
            response = supabase.rpc(
                "match_specs",
                {
                    "query_embedding": emb,
                    "match_threshold": 0.3,
                    "match_count": 5,
                    "table_name": database,
                }
            ).execute()

            rows = response.data or []

            suggestions[spec] = [
                [row["desc_normalized"], row["class_no"]]
                for row in rows
            ]

        needs_drafting = [spec for spec in not_approved if not suggestions[spec]]
        print(suggestions)
        return JSONResponse(content={"suggestions": suggestions, "needs_drafting": needs_drafting})
    except Exception as e:
        logger.error(f"Similarity matching failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/custom_draft")
@app.get("/api/custom_draft")
async def api_custom_draft(request: Request):
    if request.method != "POST":
        return JSONResponse(content={"error": "POST required"}, status_code=405)
    try:
        body = await request.json()
        user_input = body.get("user_input")
        database = body.get("database") or "IPOS"
        if not user_input or not isinstance(user_input, list):
            return JSONResponse(content={"error": "Invalid or missing user input"}, status_code=400)
        results = phase_three_handle_no_matches(user_input, services_state["supabase"])
        return JSONResponse(content={"drafts": results})
    except Exception as e:
        logger.error(f"Custom draft generation failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/transcribe")
async def create_transcription(file: UploadFile = File(...), model: str = Form("canary")):
    supabase = services_state["supabase"]
    ext = os.path.splitext(file.filename or "")[1].lower()

    if ext not in SUPPORTED_AUDIO_FORMATS:
        raise HTTPException(status_code=400, detail="Unsupported audio format")

    if model not in TRANSCRIPTION_MODELS:
        raise HTTPException(status_code=400, detail="Invalid model")

    job_id = str(uuid.uuid4())
    gcs_path = f"transcriptions/originals/{job_id}/{file.filename or 'audio'}"

    try:
        signed_url = upload_uploadfile_to_gcs(file, gcs_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"GCS upload failed: {e}")

    payload = {
        "id": job_id,
        "original_filename": file.filename,
        "content_type": file.content_type,
        "model": model,
        "audio_gcs_path": gcs_path,
        "audio_gcs_signed_url": signed_url,
        "status": "queued",
        "current_stage": "queued",
        "progress_percent": 0,
        "partial_text": "",
    }

    try:
        supabase.table("transcription_jobs").insert(payload).execute()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to create transcription job: {e}")

    try:
        enqueue_transcription_job(job_id)
    except Exception as e:
        supabase.table("transcription_jobs").update({
            "status": "failed",
            "current_stage": "activation_failed",
            "progress_percent": 100,
            "error_message": f"Failed to start transcription processor: {e}",
        }).eq("id", job_id).execute()

        raise HTTPException(status_code=500, detail=f"Failed to enqueue transcription job: {e}")

    return {
        "job_id": job_id,
        "status": "queued",
        "progress_percent": 0,
    }


@app.get("/transcriptions/{job_id}")
def get_transcription(job_id: str):
    supabase = services_state["supabase"]
    try:
        res = supabase.table("transcription_jobs").select("*").eq("id", job_id).limit(1).execute()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to fetch job: {e}")

    rows = res.data or []
    if not rows:
        raise HTTPException(status_code=404, detail="Job not found")

    return rows[0]


# Shortcuts API endpoints
@app.get("/api/shortcuts")
async def get_shortcuts():
    """Get all shortcuts organised by category"""
    try:
        all_shortcuts = get_all_shortcuts()
        categories = get_categories()
        
        # Organize shortcuts by category
        shortcuts_by_category = {}
        for category in categories:
            shortcuts_by_category[category] = get_shortcuts_by_category(category)
        
        return {
            "categories": categories,
            "shortcuts": shortcuts_by_category
        }
    except Exception as e:
        logger.error(f"Error fetching shortcuts: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/shortcuts/categories")
async def get_shortcut_categories():
    """Get all available shortcut categories"""
    try:
        categories = get_categories()
        return {"categories": categories}
    except Exception as e:
        logger.error(f"Error fetching categories: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/shortcuts/category/{category}")
async def get_shortcuts_for_category(category: str):
    """Get shortcuts for a specific category"""
    try:
        shortcuts = get_shortcuts_by_category(category)
        return {"category": category, "shortcuts": shortcuts}
    except Exception as e:
        logger.error(f"Error fetching shortcuts for category {category}: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/shortcuts/{shortcut_id}")
async def get_shortcut(shortcut_id: str):
    """Get a specific shortcut by ID"""
    try:
        shortcut = get_shortcut_by_id(shortcut_id)
        if not shortcut:
            raise HTTPException(status_code=404, detail="Shortcut not found")
        return shortcut
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error fetching shortcut {shortcut_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Fallback OPTIONS handler for CORS preflight
@app.options("/{full_path:path}")
async def options_catch_all(full_path: str, request: Request):
    """Handle CORS preflight requests"""
    logger.debug(f"OPTIONS request for: {full_path}")
    return {"ok": True}

@app.get("/debug-ping")
async def debug_ping():
    """Lightweight connectivity check for debugging"""
    return {"ok": True}

# Favicon proxy for grounding sources (avoids third-party requests from add-in taskpane)
# Allow www.google.com for /s2/favicons and any *.gstatic.com (t0, t1, t2, ... tN) for /faviconV2
FAVICON_ALLOWED_PATHS = ("/s2/favicons", "/faviconV2")


def _is_allowed_favicon_url(url: str) -> bool:
    try:
        parsed = urlparse(url)
        if parsed.scheme != "https":
            return False
        host = (parsed.netloc or "").lower().rstrip("/")
        path = (parsed.path or "").lower()
        if not any(path.startswith(p) for p in FAVICON_ALLOWED_PATHS):
            return False
        # Google favicon API: www.google.com or any gstatic subdomain (t0, t1, t2, ... tN)
        if host == "www.google.com":
            return True
        if host == "gstatic.com" or host.endswith(".gstatic.com"):
            return True
        return False
    except Exception:
        return False


# CORS headers for favicon-proxy (image responses must expose these for cross-origin img in add-in)
FAVICON_CORS_HEADERS = {
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Methods": "GET, OPTIONS",
    "Access-Control-Allow-Headers": "*",
}


FAVICON_PROXY_TIMEOUT = 8
FAVICON_PROXY_MAX_ATTEMPTS = 3


def _fetch_favicon_sync(url: str):
    """Blocking fetch for favicon (run in thread pool to avoid blocking event loop)."""
    return requests.get(
        url,
        timeout=FAVICON_PROXY_TIMEOUT,
        headers={"User-Agent": "LexieBackend/1.0 (Favicon Proxy)"},
    )


@app.get("/favicon-proxy")
async def favicon_proxy(url: str = Query(..., description="Favicon URL to fetch (Google/gstatic only)")):
    """Proxy favicon requests from Google/gstatic so the add-in only hits the backend (no extra AppDomains)."""
    if not _is_allowed_favicon_url(url):
        raise HTTPException(status_code=400, detail="URL must be a Google or gstatic favicon URL")
    for attempt in range(FAVICON_PROXY_MAX_ATTEMPTS):
        try:
            resp = await run_in_threadpool(_fetch_favicon_sync, url)
            if resp.status_code == 404:
                # Upstream (e.g. Google favicon API) has no favicon for this domain; return 204 so frontend can show placeholder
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
        except requests.RequestException as e:
            if attempt < FAVICON_PROXY_MAX_ATTEMPTS - 1:
                await asyncio.sleep(0.5 * (attempt + 1))  # 0.5s, then 1s before next try
            else:
                logger.warning(f"Favicon proxy failed for {url[:80]} after {FAVICON_PROXY_MAX_ATTEMPTS} attempts: {e}")
                raise HTTPException(status_code=502, detail="Failed to fetch favicon")

# Error handlers
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Global exception handler for unhandled errors"""
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    
    # Ensure CORS headers are present even on 500 errors
    headers = {
        "Access-Control-Allow-Origin": request.headers.get("origin", "*"),
        "Access-Control-Allow-Credentials": "true",
        "Access-Control-Allow-Methods": "*",
        "Access-Control-Allow-Headers": "*",
    }
    
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "detail": str(exc) if ENVIRONMENT == "development" else "An unexpected error occurred"
        },
        headers=headers
    )

@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    """Handle HTTP exceptions"""
    logger.warning(f"HTTP exception: {exc.status_code} - {exc.detail}")
    
    headers = {
        "Access-Control-Allow-Origin": request.headers.get("origin", "*"),
        "Access-Control-Allow-Credentials": "true",
        "Access-Control-Allow-Methods": "*",
        "Access-Control-Allow-Headers": "*",
    }

    return JSONResponse(
        status_code=exc.status_code,
        content={"error": exc.detail},
        headers=headers
    )
    
# -----------------------------
# Gemini helpers (as-is, but safer if env vars)
# -----------------------------
_VERTEX_INITIALIZED = False

def _init_vertex():
    global _VERTEX_INITIALIZED
    if _VERTEX_INITIALIZED:
        return
    if not GOOGLE_CLOUD_PROJECT:
        raise RuntimeError("GOOGLE_CLOUD_PROJECT not set")
    vertexai.init(project=GOOGLE_CLOUD_PROJECT, location=GOOGLE_CLOUD_LOCATION)
    _VERTEX_INITIALIZED = True


def callGemini(sys_prompt_text: str, human_template: str, model_name: str = "gemini-2.0-flash") -> dict:
    """
    Vertex AI Gemini call.
    Auth is handled via GOOGLE_APPLICATION_CREDENTIALS (service account json).
    Returns: {"response": "<cleaned text>"}
    """
    try:
        _init_vertex()

        model = GenerativeModel(model_name)

        # Vertex doesn't need your JSON payload format; just send combined prompt.
        prompt = f"{sys_prompt_text}\n\n{human_template}"

        resp = model.generate_content(prompt)
        text = getattr(resp, "text", "") or ""

        cleaned = re.sub(r"^```(?:json|jsx)?\n?|```$", "", text.strip(), flags=re.IGNORECASE)
        return {"response": cleaned}

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail={
                "error": "Failed to get response from Vertex Gemini",
                "details": str(e),
            },
        )

def callGeminiStructured(sys_prompt: str, user_prompt: str, schema=None):
    primary_model_name = "gemini-2.5-pro"
    fallback_model_name = "gemini-2.5-flash"
    
    def attempt_generation(model_name):
        model = GenerativeModel(model_name, system_instruction=[Part.from_text(sys_prompt)])
        if schema:
            generation_config = GenerationConfig(
                response_mime_type="application/json",
                response_schema=schema,
                temperature=0,
            )
        else:
            generation_config = GenerationConfig(
                response_mime_type="application/json",
                temperature=0,
            )

        return model.generate_content(
            [Content(role="user", parts=[Part.from_text(user_prompt)])],
            generation_config=generation_config,
        )

    try:
        response = attempt_generation(primary_model_name)
    except Exception as e:
        logger.warning(f"callGeminiStructured: Primary model {primary_model_name} failed ({e}). Falling back to {fallback_model_name}...")
        try:
            response = attempt_generation(fallback_model_name)
        except Exception as fallback_e:
            logger.error(f"callGeminiStructured: Fallback model {fallback_model_name} also failed: {fallback_e}")
            raise HTTPException(status_code=500, detail=f"Failed to generate structured content (both primary and fallback failed). Details: {e}")

    # This is already valid JSON
    return json.loads(response.text)

PDF_CT = "application/pdf"
DOCX_CT = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"

# -----------------------------
# ADI helper
# -----------------------------
def callADI_bytes(file_bytes: bytes, *, content_type: str) -> str:
    endpoint = os.getenv("ADI_ENDPOINT", "REPLACE_ME")
    key = os.getenv("ADI_KEY", "REPLACE_ME")

    if endpoint == "REPLACE_ME" or key == "REPLACE_ME":
        raise HTTPException(status_code=500, detail="ADI_ENDPOINT / ADI_KEY not set")

    client = DocumentIntelligenceClient(endpoint=endpoint, credential=AzureKeyCredential(key))

    try:
        poller = client.begin_analyze_document(
            "prebuilt-layout",
            body=BytesIO(file_bytes),              # IO[bytes] path :contentReference[oaicite:1]{index=1}
            content_type=content_type,             # tell ADI what you’re sending
            output_content_format=DocumentContentFormat.MARKDOWN,
        )
        result: AnalyzeResult = poller.result()
        return result.content or ""
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


def detect_content_type(file: UploadFile) -> str:
    filename = (file.filename or "").lower()
    raw_ct = (file.content_type or "").lower()

    if raw_ct == PDF_CT or filename.endswith(".pdf"):
        return PDF_CT
    if raw_ct == DOCX_CT or filename.endswith(".docx"):
        return DOCX_CT
    raise HTTPException(status_code=400, detail="Please upload a PDF or DOCX")


def extract_text_pdf_pymupdf(file_bytes: bytes) -> str:
    """Extract embedded text from a text-based PDF using PyMuPDF."""
    try:
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        parts = []
        for page in doc:
            t = page.get_text("text").strip()
            if t:
                parts.append(t)
        return "\n\n".join(parts).strip()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"PDF extraction failed: {e}")

def extract_text_docx(file_bytes: bytes) -> str:
    """Extract paragraphs + table cell text from a DOCX."""
    try:
        doc = Document(BytesIO(file_bytes))
        parts = []

        # Paragraphs
        for p in doc.paragraphs:
            t = (p.text or "").strip()
            if t:
                parts.append(t)

        # Tables (keep some structure with a delimiter)
        for ti, table in enumerate(doc.tables, start=1):
            parts.append(f"\n--- Table {ti} ---")
            for row in table.rows:
                cells = [(cell.text or "").strip().replace("\n", " ") for cell in row.cells]
                # Join to preserve columns roughly
                parts.append(" | ".join(cells))

        return "\n".join(parts).strip()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"DOCX extraction failed: {e}")

def extract_text_bytes(file_bytes: bytes, filename: str, content_type: str | None = None) -> str:
    """
    Dispatch extraction by filename (preferred) or content_type.
    Supports: PDF, DOCX
    """
    name = (filename or "").lower()
    ct = (content_type or "").lower()

    is_pdf = name.endswith(".pdf") or ct == "application/pdf"
    is_docx = name.endswith(".docx") or ct in (
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "application/msword",  # sometimes misreported; .doc isn't supported here though
    )

    if is_pdf:
        return extract_text_pdf_pymupdf(file_bytes)
    if is_docx:
        if not name.endswith(".docx"):
            # If you truly need legacy .doc, you'd need a different converter.
            raise HTTPException(status_code=400, detail="Only .docx is supported for Word documents.")
        return extract_text_docx(file_bytes)

    raise HTTPException(status_code=400, detail="Supported file types: PDF, DOCX")

# -----------------------------
# Compare endpoint
# -----------------------------
@app.post("/compare-docs")
async def compare_docs(
    file1: UploadFile = File(...),
    file2: UploadFile = File(...),
    optional_prompt: str = Form("")
):
    try:
        if not file1.filename or not file2.filename:
            raise HTTPException(status_code=400, detail="Please upload 2 documents.")

        ct1 = detect_content_type(file1)
        ct2 = detect_content_type(file2)

        b1 = await file1.read()
        b2 = await file2.read()

        logger.info(f"Comparing documents: {file1.filename} vs {file2.filename}")

        text1 = extract_text_bytes(b1, file1.filename, file1.content_type)
        text2 = extract_text_bytes(b2, file2.filename, file2.content_type)

        diff_task = asyncio.to_thread(callGeminiStructured, sys_prompt, user_prompt(text1, text2, optional_prompt), schema)
        summary_task = asyncio.to_thread(callGeminiStructured, sys_prompt_summary, user_prompt_summary(text1, text2, optional_prompt), schema_summary)
        
        diff_result, summary_result = await asyncio.gather(diff_task, summary_task)
        
        return {
            "diff": diff_result,        # array
            "summary": summary_result   # object
        }
    except Exception as e:
        logger.error(f"Error in compare_docs: {e}", exc_info=True)
        # Check for Resource Exhausted (429) specifically
        error_msg = str(e)
        if "429" in error_msg or "Resource exhausted" in error_msg:
            raise HTTPException(
                status_code=429, 
                detail="Gemini AI quota exceeded (Resource exhausted). Please wait a minute and try again."
            )
        
        if isinstance(e, HTTPException):
            raise e
            
        raise HTTPException(
            status_code=500,
            detail=f"Compare failed: {error_msg}"
        )


if __name__ == "__main__":
    try:
        _reload_dirs = [str(Path(__file__).resolve().parent)]
        if ENVIRONMENT == "development":
            if SSL_KEYFILE and SSL_CERTFILE:
                logger.info("Starting FastAPI server in DEVELOPMENT mode with HTTPS...")
                logger.info(f"Keyfile: {SSL_KEYFILE}")
                logger.info(f"Certfile: {SSL_CERTFILE}")
                uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True,
                        reload_dirs=_reload_dirs,
                        ssl_keyfile=SSL_KEYFILE, ssl_certfile=SSL_CERTFILE)
            else:
                logger.info("Starting FastAPI server in DEVELOPMENT mode with HTTP...")
                uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True,
                        reload_dirs=_reload_dirs)
        else:
            logger.info("Starting FastAPI server in PRODUCTION mode...")
            uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)
    except Exception as e:
        logger.error(f"Failed to start server: {e}")
        sys.exit(1)
