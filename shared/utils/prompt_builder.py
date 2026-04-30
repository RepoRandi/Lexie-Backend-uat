"""
Prompt Builder Service
Handles prompt template construction and document context assembly
Moved from frontend for better maintainability and security
"""

from typing import Optional, Dict, List
import logging

logger = logging.getLogger(__name__)


class PromptBuilder:
    """Service for building prompts from templates and document context"""
    
    # Template prompt dictionary - moved from frontend
    TEMPLATE_PROMPTS = {
        "summarise": "Summarise the following text concisely while keeping the main points intact:\n\n{text}",
        "removeRedundant": "Remove redundant and verbose language from the following text while preserving all meaning:\n\n{text}",
        "rephrase": "Improve the clarity of the following text while maintaining its precise meaning and professional tone:\n\n{text}",
        "expand": "Elaborate on the following text to add more detail, explanation, and precision while maintaining the same intent:\n\n{text}",
        "legal": "Review the following text for potential issues, ambiguities, or improvements from a legal perspective, and provide a revised version:\n\n{text}",
        "email": "Draft a professional email based on the following content. Make it clear, professional, and appropriate for business communication:\n\n{text}",
        "improve": "Improve the following text for clarity, conciseness, and professional presentation:\n\n{text}"
    }
    
    @staticmethod
    def build_edit_prompt(
        template: str = "improve",
        custom_instructions: str = "",
        formatted_text: str = "",
        attached_doc_context: Optional[str] = None,
        use_insertion_point: bool = False
    ) -> Dict[str, str]:
        """
        Build a complete prompt for editing operations
        
        Args:
            template: Template type (summarise, rephrase, expand, etc.)
            custom_instructions: User's custom instructions
            formatted_text: Text with structure tags to be edited
            attached_doc_context: Context from attached documents
            use_insertion_point: Whether this is for insertion at cursor
        
        Returns:
            Dictionary with 'prompt' and 'promptDescription'
        """
        # Build document content section if attached documents exist
        document_content = ""
        if attached_doc_context and attached_doc_context.strip():
            if "--- DOCUMENT" in attached_doc_context:
                # Multiple documents
                document_content = (
                    "Below are multiple separate documents. Each document is clearly marked "
                    "and should be treated as independent content. Use this information when "
                    "processing the user's request:\n\n"
                    f"{attached_doc_context}\n\n---\n\n"
                )
            else:
                # Single document
                document_content = (
                    "Below is additional context from an attached document. Use this information "
                    "when processing the user's request:\n\n"
                    f"{attached_doc_context}\n\n---\n\n"
                )
        
        # Build user instruction based on operation type
        if use_insertion_point:
            # For insertion at cursor - use custom instructions or default
            user_instruction = custom_instructions or "Generate appropriate content for this position."
            prompt_description = "Generate Content"
        else:
            # For text editing - use template or custom instructions
            if template == "custom":
                user_instruction = f"{custom_instructions}\n\n{formatted_text}"
                prompt_description = f"Custom: {custom_instructions}"
            else:
                # Use template prompt
                template_prompt = PromptBuilder.TEMPLATE_PROMPTS.get(
                    template,
                    PromptBuilder.TEMPLATE_PROMPTS["improve"]
                )
                user_instruction = template_prompt.format(text=formatted_text)
                prompt_description = template.capitalize() if template else "Improve"
        
        # Combine document content and user instruction
        full_prompt = f"{document_content}{user_instruction}"
        
        logger.info(f"Built prompt for template '{template}' with {len(full_prompt)} characters")
        
        return {
            "prompt": full_prompt,
            "promptDescription": prompt_description
        }
    
    @staticmethod
    def get_available_templates() -> List[str]:
        """Get list of available prompt templates"""
        return list(PromptBuilder.TEMPLATE_PROMPTS.keys())
    
    @staticmethod
    def format_document_context(
        doc_texts: List[str],
        doc_names: Optional[List[str]] = None
    ) -> str:
        """
        Format document texts into a context string
        
        Args:
            doc_texts: List of document text contents
            doc_names: Optional list of document names for labelling
        
        Returns:
            Formatted context string
        """
        if not doc_texts:
            return ""
        
        if len(doc_texts) == 1:
            # Single document - simple context
            return f"Context:\n\n{doc_texts[0]}"
        else:
            # Multiple documents - segmented context
            segments = []
            for idx, text in enumerate(doc_texts):
                doc_name = doc_names[idx] if doc_names and idx < len(doc_names) else f"Document {idx + 1}"
                segments.append(f"--- DOCUMENT {idx + 1}: {doc_name} ---\n\n{text}\n\n")
            
            return (
                "Below are multiple documents. Each document is clearly marked and should be "
                "treated as independent content:\n\n" + "".join(segments)
            )

