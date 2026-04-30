"""
Minimal Test Server - Self-contained fingerprinting test
Tidak butuh dependencies dari main.py

Jalankan: python test_server.py
Lalu buka: http://localhost:8000/docs
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Dict, List, Optional, Literal
from enum import Enum
from difflib import SequenceMatcher
import uvicorn
import hashlib
import re
import unicodedata
from datetime import datetime, timedelta, timezone

# ============================================
# SELF-CONTAINED: Hash Functions
# ============================================

def normalize_for_hash(text: str) -> str:
    """Normalize text for consistent hashing."""
    if not isinstance(text, str):
        text = str(text)
    text = unicodedata.normalize('NFC', text)
    text = re.sub(r'\s+', ' ', text)
    text = text.strip().lower()
    return text

def compute_paragraph_hash(text: str) -> str:
    """Compute SHA-256 hash, truncated to 16 chars."""
    normalized = normalize_for_hash(text)
    return hashlib.sha256(normalized.encode('utf-8')).hexdigest()[:16]

def calculate_similarity(text1: str, text2: str) -> float:
    """Calculate similarity between two texts (0.0 to 1.0)."""
    if not text1 and not text2:
        return 1.0
    if not text1 or not text2:
        return 0.0
    return SequenceMatcher(None, text1.lower(), text2.lower()).ratio()

# ============================================
# SELF-CONTAINED: Models
# ============================================

class ConflictType(str, Enum):
    NONE = "none"
    MINOR_EDIT = "minor_edit"
    MAJOR_EDIT = "major_edit"
    DELETED = "deleted"
    MOVED = "moved"
    CONTENT_REPLACED = "content_replaced"

class ParagraphFingerprint(BaseModel):
    id: str
    hash: str
    text: Optional[str] = None

class DocumentBaseState(BaseModel):
    suggestion_id: str
    doc_version: int = 1
    doc_fingerprint: str
    paragraphs: List[ParagraphFingerprint] = []
    paragraph_count: int
    generated_at: str
    expires_at: str

class CurrentParagraphState(BaseModel):
    id: str
    hash: str
    text: Optional[str] = None

class ConflictDetail(BaseModel):
    paragraph_id: str
    conflict_type: ConflictType
    similarity: float = 0.0
    original_text: Optional[str] = None
    current_text: Optional[str] = None
    can_auto_remap: bool = False
    suggested_action: str = ""

class ValidationRequest(BaseModel):
    suggestion_id: str
    base_state: DocumentBaseState
    current_state: List[CurrentParagraphState]

class ValidationResponse(BaseModel):
    status: Literal["valid", "conflict", "expired", "error"]
    is_stale: bool = False
    suggestion_id: str
    conflicts: List[ConflictDetail] = []
    warnings: List[str] = []

# ============================================
# FastAPI App
# ============================================

app = FastAPI(
    title="Lexie Fingerprinting Test Server",
    description="Minimal server untuk test paragraph fingerprinting endpoints",
    version="1.0.0"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================
# Endpoint: Compute Hash
# ============================================

class ComputeHashRequest(BaseModel):
    text: str

class ComputeHashResponse(BaseModel):
    text: str
    hash: str
    normalized: str

@app.post("/test/compute-hash", response_model=ComputeHashResponse)
async def test_compute_hash(request: ComputeHashRequest):
    """Test endpoint untuk compute paragraph hash"""
    hash_value = compute_paragraph_hash(request.text)
    normalized = normalize_for_hash(request.text)
    
    return ComputeHashResponse(
        text=request.text,
        hash=hash_value,
        normalized=normalized
    )

# ============================================
# Endpoint: Create Base State
# ============================================

class CreateBaseStateRequest(BaseModel):
    paragraph_map: Dict[str, Dict[str, str]]  # {id: {text, hash}}
    suggestion_id: Optional[str] = None
    doc_version: int = 1

@app.post("/test/create-base-state")
async def test_create_base_state(request: CreateBaseStateRequest):
    """Test endpoint untuk create document base state"""
    import uuid
    
    suggestion_id = request.suggestion_id or f"sug_{uuid.uuid4().hex[:12]}"
    now = datetime.now(timezone.utc)
    
    paragraphs = []
    all_hashes = []
    for para_id, para_data in request.paragraph_map.items():
        h = para_data.get("hash") or compute_paragraph_hash(para_data.get("text", ""))
        paragraphs.append(ParagraphFingerprint(
            id=para_id,
            hash=h,
            text=para_data.get("text")
        ))
        all_hashes.append(h)
    
    doc_fingerprint = hashlib.sha256("".join(sorted(all_hashes)).encode()).hexdigest()[:16]
    
    return DocumentBaseState(
        suggestion_id=suggestion_id,
        doc_version=request.doc_version,
        doc_fingerprint=doc_fingerprint,
        paragraphs=paragraphs,
        paragraph_count=len(paragraphs),
        generated_at=now.isoformat(),
        expires_at=(now + timedelta(minutes=30)).isoformat()
    )

# ============================================
# Main Endpoint: Validate Suggestion
# ============================================

@app.post("/validate-suggestion", response_model=ValidationResponse)
async def validate_suggestion(request: ValidationRequest):
    """
    Validate suggestion sebelum apply.
    Detects conflicts between base_state dan current_state.
    """
    
    base_state = request.base_state
    current_state = request.current_state
    
    # Convert current_state to dict
    current_map = {para.id: para for para in current_state}
    
    # Check expiry
    try:
        expires = datetime.fromisoformat(base_state.expires_at.replace('Z', '+00:00'))
        is_expired = datetime.now(timezone.utc) > expires
    except:
        is_expired = False
    
    if is_expired:
        return ValidationResponse(
            status="expired",
            is_stale=True,
            suggestion_id=request.suggestion_id,
            conflicts=[],
            warnings=["Suggestion has expired"]
        )
    
    conflicts: List[ConflictDetail] = []
    is_stale = False
    
    # Check each paragraph from base_state
    for base_para in base_state.paragraphs:
        para_id = base_para.id
        expected_hash = base_para.hash
        original_text = base_para.text or ""
        
        current_para = current_map.get(para_id)
        
        if not current_para:
            # Paragraph deleted
            conflicts.append(ConflictDetail(
                paragraph_id=para_id,
                conflict_type=ConflictType.DELETED,
                similarity=0.0,
                original_text=original_text,
                can_auto_remap=False,
                suggested_action="Paragraph was deleted - regenerate suggestion"
            ))
            is_stale = True
            continue
        
        current_hash = current_para.hash
        current_text = current_para.text or ""
        
        # Exact match - no conflict
        if current_hash == expected_hash:
            continue
        
        # Hash mismatch - calculate similarity
        is_stale = True
        similarity = calculate_similarity(original_text, current_text)
        
        if similarity >= 0.85:
            conflict_type = ConflictType.MINOR_EDIT
            can_auto_remap = True
            suggested_action = "Minor edit detected - safe to apply"
        elif similarity >= 0.50:
            conflict_type = ConflictType.MAJOR_EDIT
            can_auto_remap = False
            suggested_action = "Major edit - review before applying"
        else:
            conflict_type = ConflictType.CONTENT_REPLACED
            can_auto_remap = False
            suggested_action = "Content replaced - regenerate suggestion"
        
        conflicts.append(ConflictDetail(
            paragraph_id=para_id,
            conflict_type=conflict_type,
            similarity=similarity,
            original_text=original_text,
            current_text=current_text,
            can_auto_remap=can_auto_remap,
            suggested_action=suggested_action
        ))
    
    # Determine status
    if not conflicts:
        status = "valid"
    elif all(c.can_auto_remap for c in conflicts):
        status = "valid"  # All minor edits
    else:
        status = "conflict"
    
    return ValidationResponse(
        status=status,
        is_stale=is_stale,
        suggestion_id=request.suggestion_id,
        conflicts=conflicts,
        warnings=[]
    )

# ============================================
# Health Check
# ============================================

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "service": "Lexie Fingerprinting Test Server",
        "endpoints": [
            "/test/compute-hash",
            "/test/create-base-state",
            "/validate-suggestion"
        ]
    }

@app.get("/")
async def root():
    return {
        "message": "Lexie Fingerprinting Test Server",
        "docs": "/docs",
        "endpoints": {
            "compute_hash": "/test/compute-hash",
            "create_base_state": "/test/create-base-state",
            "validate_suggestion": "/validate-suggestion",
            "health": "/health"
        }
    }

# ============================================
# Run Server
# ============================================

if __name__ == "__main__":
    print("\n" + "="*60)
    print("🚀 Starting Lexie Fingerprinting Test Server")
    print("="*60)
    print("\n📍 Server akan jalan di: http://localhost:8000")
    print("📖 Swagger UI: http://localhost:8000/docs")
    print("\n✅ Endpoints yang tersedia:")
    print("   - POST /test/compute-hash")
    print("   - POST /test/create-base-state")
    print("   - POST /validate-suggestion")
    print("   - GET  /health")
    print("\n" + "="*60 + "\n")
    
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )
