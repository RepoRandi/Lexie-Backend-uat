import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, File, Form, Header, HTTPException, UploadFile
from pydantic import BaseModel
import logging

from helper import process_document
from shared.utils.file_icon_helper import normalize_filename_with_extension, get_file_extension

logger = logging.getLogger(__name__)

router = APIRouter()

# Models
class FolderCreate(BaseModel):
    name: str
    parent_id: Optional[str] = None

class FolderUpdate(BaseModel):
    name: Optional[str] = None
    parent_id: Optional[str] = None

class MoveDocument(BaseModel):
    folder_id: Optional[str] = None

class BatchDelete(BaseModel):
    document_ids: List[str]

# Endpoints

@router.get("/api/documents")
async def get_documents(
    x_user_id: Optional[str] = Header(None, alias="X-User-Id")
):
    """
    Returns empty list - frontend manages all document storage in IndexedDB.
    Kept for API compatibility.
    """
    if not x_user_id:
        raise HTTPException(status_code=401, detail="User not authenticated")
    return {"documents": []}

@router.post("/api/documents/upload")
async def upload_document(
    file: UploadFile = File(...),
    folder_id: Optional[str] = Form(None),
    x_user_id: Optional[str] = Header(None, alias="X-User-Id")
):
    """
    Process document in memory and return processed data.
    Frontend stores everything in IndexedDB - backend is stateless.
    """
    if not x_user_id:
        raise HTTPException(status_code=401, detail="User not authenticated")

    try:
        # Generate ID for the document
        doc_id = str(uuid.uuid4())
        
        # Read file content into memory
        content = await file.read()
        
        # Compute hash for duplicate detection (frontend will check this)
        import hashlib
        file_hash = hashlib.sha256(content).hexdigest()
        
        # Extract text content (process in memory)
        await file.seek(0)
        try:
            text_content = await process_document(file)
        except Exception as e:
            logger.warning(f"Failed to process document text: {e}")
            text_content = ""
        
        # Ensure filename has extension for proper icon display
        normalized_filename = normalize_filename_with_extension(
            file.filename, 
            file.content_type
        )
        
        # Return processed data - frontend will store in IndexedDB
        return {
            "id": doc_id,
            "user_id": x_user_id,
            "title": normalized_filename,  # Document title (filename with extension)
            "content": text_content,
            "text": text_content,  # Alias for compatibility
            "type": "RAG",  # Default type
            "file_type": file.content_type,  # MIME type for reference
            "file_extension": get_file_extension(normalized_filename, file.content_type),  # Store extension explicitly for icon display
            "folder_id": folder_id,
            "hash": file_hash,  # SHA-256 hash for duplicate detection
            "created_at": datetime.now(timezone.utc).isoformat(),
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "size": len(content)
        }

    except Exception as e:
        logger.error(f"Failed to process document: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/api/documents/{document_id}")
async def get_document(
    document_id: str,
    x_user_id: Optional[str] = Header(None, alias="X-User-Id")
):
    """
    Returns 404 - frontend manages all document storage in IndexedDB.
    Kept for API compatibility.
    """
    raise HTTPException(status_code=404, detail="Document not found - frontend manages document storage")

@router.delete("/api/documents/{document_id}")
async def delete_document(
    document_id: str,
    x_user_id: Optional[str] = Header(None, alias="X-User-Id")
):
    """
    Returns success - frontend handles actual deletion from IndexedDB.
    Kept for API compatibility.
    """
    if not x_user_id:
        raise HTTPException(status_code=401, detail="User not authenticated")
    return {"message": "Document deleted successfully"}

@router.post("/api/documents/batch-delete")
async def batch_delete_documents(
    batch: BatchDelete,
    x_user_id: Optional[str] = Header(None, alias="X-User-Id")
):
    """
    Returns success - frontend handles actual deletion from IndexedDB.
    Kept for API compatibility.
    """
    if not x_user_id:
        raise HTTPException(status_code=401, detail="User not authenticated")
    return {"message": f"Deleted {len(batch.document_ids)} documents"}

@router.put("/api/documents/{document_id}/move")
async def move_document(
    document_id: str,
    move_data: MoveDocument,
    x_user_id: Optional[str] = Header(None, alias="X-User-Id")
):
    """
    Returns success - frontend handles actual move in IndexedDB.
    Kept for API compatibility.
    """
    if not x_user_id:
        raise HTTPException(status_code=401, detail="User not authenticated")
    return {
        "id": document_id,
        "folder_id": move_data.folder_id,
        "updated_at": datetime.now(timezone.utc).isoformat()
    }

# Folders Endpoints
# Note: Frontend manages folders in IndexedDB, but we keep these endpoints
# for API compatibility. They return success but don't persist anything.

@router.get("/api/folders")
async def get_folders(
    x_user_id: Optional[str] = Header(None, alias="X-User-Id")
):
    """
    Returns empty list - frontend manages all folder storage in IndexedDB.
    Kept for API compatibility.
    """
    if not x_user_id:
        raise HTTPException(status_code=401, detail="User not authenticated")
    return {"folders": []}

@router.post("/api/folders")
async def create_folder(
    folder: FolderCreate,
    x_user_id: Optional[str] = Header(None, alias="X-User-Id")
):
    """
    Returns folder data - frontend stores in IndexedDB.
    Kept for API compatibility.
    """
    if not x_user_id:
        raise HTTPException(status_code=401, detail="User not authenticated")
    
    return {
        "id": str(uuid.uuid4()),
        "user_id": x_user_id,
        "name": folder.name,
        "parent_id": folder.parent_id,
        "created_at": datetime.now(timezone.utc).isoformat()
    }

@router.put("/api/folders/{folder_id}")
async def update_folder(
    folder_id: str,
    folder: FolderUpdate,
    x_user_id: Optional[str] = Header(None, alias="X-User-Id")
):
    """
    Returns success - frontend handles actual update in IndexedDB.
    Kept for API compatibility.
    """
    if not x_user_id:
        raise HTTPException(status_code=401, detail="User not authenticated")
    
    return {
        "id": folder_id,
        "name": folder.name,
        "parent_id": folder.parent_id,
        "updated_at": datetime.now(timezone.utc).isoformat()
    }

@router.delete("/api/folders/{folder_id}")
async def delete_folder(
    folder_id: str,
    x_user_id: Optional[str] = Header(None, alias="X-User-Id")
):
    """
    Returns success - frontend handles actual deletion from IndexedDB.
    Kept for API compatibility.
    """
    if not x_user_id:
        raise HTTPException(status_code=401, detail="User not authenticated")
    return {"message": "Folder deleted successfully"}

# Sync endpoints - frontend manages all data, these are just for compatibility
@router.post("/api/sync/from-frontend")
async def sync_from_frontend(
    data: Dict[str, Any],
    x_user_id: Optional[str] = Header(None, alias="X-User-Id")
):
    """
    Frontend manages all data in IndexedDB - this endpoint just acknowledges.
    """
    return {"status": "synced"}

@router.get("/api/sync/to-frontend")
async def sync_to_frontend(
    x_user_id: Optional[str] = Header(None, alias="X-User-Id")
):
    """
    Returns empty - frontend manages all data in IndexedDB.
    """
    if not x_user_id:
        raise HTTPException(status_code=401, detail="User not authenticated")
    
    return {
        "documents": [],
        "folders": []
    }
