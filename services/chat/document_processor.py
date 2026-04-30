"""
Document Processor for Chat Service
Handles document content extraction, structure tagging, and sanitization
"""

import re
from typing import Dict, Optional, Any
from shared.config.logger import get_logger
from shared.utils.text_processor import TextTagger

logger = get_logger(__name__)


class DocumentProcessor:
    """Processes document content for chat context"""
    
    @staticmethod
    def sanitize_document_content(content: str) -> str:
        """
        Sanitize document content by removing control characters and normalizing whitespace
        
        Args:
            content: Raw document content string
            
        Returns:
            Sanitized content string
        """
        if not content or not isinstance(content, str):
            return ""
        
        # Remove control characters (except newlines and tabs)
        sanitized = re.sub(r'[\x00-\x08\x0B-\x0C\x0E-\x1F]', '', content)
        
        # Normalize non-breaking spaces to regular spaces
        sanitized = sanitized.replace('\u00A0', ' ')
        
        return sanitized
    
    @staticmethod
    def _process_single_content(
        raw_content: str,
        structure: Optional[Dict[str, Any]],
        options: Dict[str, Any]
    ) -> str:
        """Apply tagging (if any) and sanitization to a single raw content string. Used for both single and dual (tracked-changes) flows."""
        skip_structure_tagging = options.get("skipStructureTagging", False)
        tag_options = {
            "preserveExistingTags": options.get("preserveExistingTags", True),
            "tagParagraphs": options.get("tagParagraphs", True),
            "tagLists": options.get("tagLists", True),
            "tagComments": options.get("tagComments", True),
            "tagFootnotes": options.get("tagFootnotes", True),
        }
        if skip_structure_tagging:
            tagged_content = raw_content
        else:
            if structure:
                try:
                    tagged_content = TextTagger.add_structure_tags(
                        raw_content,
                        structure,
                        tag_options
                    )
                except Exception as e:
                    logger.error(f"Error applying structure tags: {e}")
                    tagged_content = raw_content
            else:
                tagged_content = TextTagger.wrap_paragraphs(raw_content)
        return DocumentProcessor.sanitize_document_content(tagged_content)

    @staticmethod
    def process_document_content(
        raw_content: Optional[str] = None,
        structure: Optional[Dict[str, Any]] = None,
        title: Optional[str] = None,
        options: Optional[Dict[str, Any]] = None,
        raw_content_cleaned: Optional[str] = None,
        raw_content_accepted: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Process raw document content with structure tagging and sanitization
        Frontend has already decided whether to use selection or full document.
        When the Word document has tracked changes, frontend can send both
        raw_content_cleaned (reject all) and raw_content_accepted (accept all)
        for dual-context chat; editor flow is unaffected (single raw_content only).
        
        Args:
            raw_content: Raw document text (selection or full document, chosen by frontend)
            structure: Document structure information
            title: Document title
            options: Processing options
            raw_content_cleaned: Original document text with tracked changes rejected (chat only)
            raw_content_accepted: Modified document text with tracked changes accepted (chat only)
            
        Returns:
            Dictionary with processed content, title, and metadata.
            If both raw_content_cleaned and raw_content_accepted are provided, returns
            content_cleaned, content_accepted, and has_tracked_changes=True.
        """
        options = options or {}
        final_title = title or "Current Document"
        if not final_title or final_title == "Untitled Document":
            final_title = "Current Document"

        # Tracked-changes path: both cleaned and accepted provided (chat only)
        if (
            raw_content_cleaned is not None
            and raw_content_accepted is not None
            and isinstance(raw_content_cleaned, str)
            and isinstance(raw_content_accepted, str)
            and (raw_content_cleaned.strip() or raw_content_accepted.strip())
        ):
            logger.info("process_document_content: path=tracked_changes", {
                "raw_cleaned_length": len(raw_content_cleaned or ""),
                "raw_accepted_length": len(raw_content_accepted or ""),
                "title": final_title,
            })
            content_cleaned = DocumentProcessor._process_single_content(
                raw_content_cleaned or "", structure, options
            )
            content_accepted = DocumentProcessor._process_single_content(
                raw_content_accepted or "", structure, options
            )
            logger.info("process_document_content: path=tracked_changes stage=done", {
                "cleaned_length": len(content_cleaned),
                "accepted_length": len(content_accepted),
                "title": final_title,
            })
            return {
                "content_cleaned": content_cleaned,
                "content_accepted": content_accepted,
                "title": final_title,
                "processed": True,
                "has_tracked_changes": True,
            }

        # Single-content path (existing behaviour for editor and chat without tracked changes)
        logger.info("process_document_content: path=single_content", {
            "has_raw_content": bool(raw_content),
            "raw_content_type_ok": isinstance(raw_content, str),
        })
        if not raw_content:
            raw_content = ""
        if not isinstance(raw_content, str):
            logger.warning("process_document_content: path=single_content stage=misfire reason=invalid_content", {
                "raw_content_type": type(raw_content).__name__,
            })
            return {
                "content": "",
                "title": final_title,
                "processed": False
            }
        
        sanitized_content = DocumentProcessor._process_single_content(
            raw_content, structure, options
        )
        logger.info("process_document_content: path=single_content stage=done", {
            "original_length": len(raw_content),
            "processed_length": len(sanitized_content),
            "title": final_title,
            "has_structure": structure is not None,
            "skip_structure_tagging": options.get("skipStructureTagging", False),
        })
        return {
            "content": sanitized_content,
            "title": final_title,
            "processed": True,
            "original_length": len(raw_content),
            "processed_length": len(sanitized_content)
        }
    
    @staticmethod
    def create_document_message(
        content: str,
        title: str
    ) -> Dict[str, str]:
        """
        Create a document message for AI context
        
        Args:
            content: Processed document content
            title: Document title
            
        Returns:
            Message dictionary with role and content
        """
        if not content or not content.strip():
            return None
        
        document_content = (
            f'Below is text from the document titled "{title}" that the user has provided for further inspection. '
            'Focus your response on this specific text.\n\n'
            f'{content}'
        )
        
        return {
            "role": "model",
            "content": document_content
        }

