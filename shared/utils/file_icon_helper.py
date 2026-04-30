"""
File Icon Helper - Provides consistent file extension extraction
for both backend and frontend icon display
"""
import mimetypes
import os
from typing import Optional

# MIME type to extension mapping (for cases where content_type is available but filename isn't)
MIME_TO_EXT = {
    "application/pdf": "pdf",
    "application/msword": "doc",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "docx",
    "application/vnd.ms-excel": "xls",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": "xlsx",
    "application/vnd.ms-powerpoint": "ppt",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation": "pptx",
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/jpg": "jpg",
    "image/gif": "gif",
    "image/bmp": "bmp",
    "image/svg+xml": "svg",
    "image/webp": "webp",
    "text/plain": "txt",
    "message/rfc822": "eml",
    "application/vnd.ms-outlook": "msg",
}

def get_file_extension(filename: Optional[str] = None, content_type: Optional[str] = None) -> str:
    """
    Extract file extension from filename or content_type
    
    Args:
        filename: File name (e.g., "document.pdf")
        content_type: MIME type (e.g., "application/pdf")
        
    Returns:
        File extension without dot (e.g., "pdf", "docx")
    """
    # First try to get extension from filename
    if filename:
        # Extract extension from filename
        _, ext = os.path.splitext(filename)
        if ext:
            # Remove the dot and return lowercase
            return ext[1:].lower()
    
    # Fallback: try to get extension from content_type
    if content_type:
        # Check our mapping first
        if content_type in MIME_TO_EXT:
            return MIME_TO_EXT[content_type]
        
        # Try mimetypes library
        try:
            ext = mimetypes.guess_extension(content_type)
            if ext:
                # Remove the dot and normalize
                ext = ext[1:].lower()
                # Normalize jpeg/jpg
                if ext in ["jpe", "jpeg"]:
                    return "jpg"
                return ext
        except Exception:
            pass
    
    # Final fallback
    return "file"

def normalize_filename_with_extension(filename: Optional[str], content_type: Optional[str] = None) -> str:
    """
    Ensure filename has a proper extension, adding it from content_type if missing
    
    Args:
        filename: Original filename (may or may not have extension)
        content_type: MIME type to derive extension from if filename lacks one
        
    Returns:
        Filename with guaranteed extension
    """
    if not filename:
        ext = get_file_extension(None, content_type)
        return f"Document.{ext}"
    
    # Check if filename already has extension
    _, ext = os.path.splitext(filename)
    if ext and len(ext) > 1:
        # Has extension, return as-is
        return filename
    
    # No extension, try to add one from content_type
    if content_type:
        ext = get_file_extension(None, content_type)
        if ext != "file":
            return f"{filename}.{ext}"
    
    # Can't determine extension, return as-is
    return filename
