"""
Unified text processing module for backend
Consolidates text cleaning, tagging, and parsing operations
"""

import re
from typing import Dict, List, Optional, Any
import logging

logger = logging.getLogger(__name__)


class TextCleaner:
    """Text cleaning operations"""
    
    @staticmethod
    def clean(text: str, options: Dict[str, Any] = None) -> str:
        """Basic text cleaning"""
        if not text or not isinstance(text, str):
            return ""
        
        options = options or {}
        preserve_indentation = options.get("preserveIndentation", False)
        preserve_multiple_spaces = options.get("preserveMultipleSpaces", False)
        max_consecutive_newlines = options.get("maxConsecutiveNewlines", 2)
        trim_lines = options.get("trimLines", True)
        remove_empty_lines = options.get("removeEmptyLines", False)
        
        cleaned = text
        
        # Normalize line breaks
        cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
        
        # Handle line trimming
        if trim_lines:
            lines = cleaned.split("\n")
            if preserve_indentation:
                cleaned = "\n".join(line.rstrip() for line in lines)
            else:
                cleaned = "\n".join(line.strip() for line in lines)
        
        # Remove empty lines if requested
        if remove_empty_lines:
            lines = cleaned.split("\n")
            cleaned = "\n".join(line for line in lines if line.strip())
        
        # Normalize spaces
        if not preserve_multiple_spaces:
            cleaned = re.sub(r'[ \t]+', ' ', cleaned)
        
        # Limit consecutive newlines
        if max_consecutive_newlines > 0:
            pattern = r'\n{' + str(max_consecutive_newlines + 1) + ',}'
            cleaned = re.sub(pattern, '\n' * max_consecutive_newlines, cleaned)
        
        # Handle indentation
        if not preserve_indentation:
            cleaned = re.sub(r'^[ \t]+', '', cleaned, flags=re.MULTILINE)
        
        return cleaned.strip()
    
    @staticmethod
    def strip_markup(text: str, options: Dict[str, Any] = None) -> str:
        """Remove all markup including structured tags"""
        if not text or not isinstance(text, str):
            return ""
        
        options = options or {}
        preserve_structure = options.get("preserveStructure", False)
        
        if preserve_structure:
            return TextCleaner._strip_markup_with_structure(text)
        
        # Simple markup removal
        cleaned = text
        cleaned = re.sub(r'</?para>', '', cleaned)
        cleaned = re.sub(r'</?list_lvl_\d+[^>]*>', '', cleaned)
        cleaned = re.sub(r'</?comment>', '', cleaned)
        cleaned = re.sub(r'</?footnote>', '', cleaned)
        cleaned = re.sub(r'</?endnote>', '', cleaned)
        cleaned = re.sub(r'<[^>]+>', '', cleaned)  # HTML tags
        cleaned = re.sub(r'HYPERLINK\s+"[^"]*"', '', cleaned)
        cleaned = re.sub(r'\{[^}]*\}', '', cleaned)
        cleaned = re.sub(r'[\u0001-\u0008\u000B-\u001F\u007F-\u009F]', '', cleaned)
        
        return cleaned.strip()
    
    @staticmethod
    def _strip_markup_with_structure(text: str) -> str:
        """Strip markup while preserving nested structure"""
        processed_text = text
        nested_elements = []
        element_index = 0
        
        # Replace innermost list elements first
        for level in range(5, 0, -1):
            pattern = rf'<list_lvl_{level}[^>]*>(.*?)</list_lvl_{level}>'
            def replace_func(match):
                nonlocal element_index
                content = match.group(1)
                if re.search(r'<list_lvl_\d+[^>]*>', content):
                    return match.group(0)  # Leave for next iteration
                else:
                    nested_elements.append(content.strip())
                    placeholder = f'__LIST_ELEMENT_{element_index}__'
                    element_index += 1
                    return placeholder
            
            processed_text = re.sub(pattern, replace_func, processed_text, flags=re.DOTALL)
        
        # Extract para elements
        para_matches = re.findall(r'<para[^>]*>(.*?)</para>', processed_text, flags=re.DOTALL)
        elements = []
        
        for match in para_matches:
            content = match
            content = re.sub(r'__LIST_ELEMENT_(\d+)__', 
                           lambda m: '\n' + nested_elements[int(m.group(1))], 
                           content)
            elements.append(content.strip())
        
        # Extract remaining list elements
        remaining_list_matches = re.findall(r'<list_lvl_\d+[^>]*>(.*?)</list_lvl_\d+>', 
                                           processed_text, flags=re.DOTALL)
        for match in remaining_list_matches:
            content = match
            content = re.sub(r'__LIST_ELEMENT_(\d+)__', 
                           lambda m: '\n' + nested_elements[int(m.group(1))], 
                           content)
            elements.append(content.strip())
        
        if elements:
            return '\n'.join(elements)
        
        return TextCleaner.strip_markup(text, {"preserveStructure": False})
    
    @staticmethod
    def remove_non_printable_chars(text: str) -> str:
        """Remove non-printable characters"""
        if not text or not isinstance(text, str):
            return ""
        
        # Remove private use area characters
        text = re.sub(r'[\uE000-\uF8FF]', '', text)
        # Keep printable ASCII and specific Unicode ranges
        text = re.sub(r'[^\x20-\x7E\u00A0-\u024F\u1E00-\u1EFF]', '', text)
        
        return text
    
    @staticmethod
    def normalize_for_diff(text: str) -> str:
        """Normalize text for diff comparison"""
        return TextCleaner.clean(text, {
            "preserveIndentation": False,
            "preserveMultipleSpaces": False,
            "maxConsecutiveNewlines": 2,
            "trimLines": True,
            "removeEmptyLines": False,
        })


class TextTagger:
    """Text tagging operations for semantic enrichment"""
    
    @staticmethod
    def add_structure_tags(text: str, structure: Dict[str, Any] = None, 
                          options: Dict[str, Any] = None) -> str:
        """Add semantic tags to text based on structure"""
        if not text or not isinstance(text, str):
            return ""
        
        options = options or {}
        preserve_existing_tags = options.get("preserveExistingTags", False)
        tag_paragraphs = options.get("tagParagraphs", True)
        tag_lists = options.get("tagLists", True)
        tag_comments = options.get("tagComments", True)
        tag_footnotes = options.get("tagFootnotes", True)
        
        # Check if already tagged
        if preserve_existing_tags and TextTagger.has_structure_tags(text):
            return text
        
        has_inline_annotations = "<comment>" in text or "<footnote>" in text
        
        if not structure or not structure.get("paragraphs"):
            if has_inline_annotations:
                return f"<para>{text}</para>"
            else:
                return TextTagger.wrap_paragraphs(text)
        
        tagged_text = ""
        paragraphs = structure.get("paragraphs", [])
        
        for i, para in enumerate(paragraphs):
            para_text = para.get("text", "")
            
            if not para_text.strip() and not has_inline_annotations:
                continue
            
            if para.get("isListItem") and tag_lists:
                level = para.get("listLevel", 1)
                list_type = para.get("listType", "bulleted")
                marker = para.get("listMarker", "")
                tagged_text += f'<list_lvl_{level} type="{list_type}" marker="{marker}">{para_text}</list_lvl_{level}>'
            elif tag_paragraphs:
                tagged_text += f"<para>{para_text}</para>"
            else:
                tagged_text += para_text
            
            if i < len(paragraphs) - 1:
                tagged_text += "\n"
        
        if tagged_text and not tagged_text.endswith("\n"):
            tagged_text += "\n"
        
        return tagged_text
    
    @staticmethod
    def remove_tags(text: str, options: Dict[str, Any] = None) -> str:
        """Remove all tags from text"""
        if not text or not isinstance(text, str):
            return ""
        
        options = options or {}
        preserve_annotations = options.get("preserveAnnotations", False)
        remove_empty_lines = options.get("removeEmptyLines", False)
        
        cleaned = text
        cleaned = re.sub(r'</?para>', '', cleaned)
        cleaned = re.sub(r'</?list_lvl_\d+[^>]*>', '', cleaned)
        cleaned = re.sub(r'</?h\d>', '', cleaned)
        
        if not preserve_annotations:
            cleaned = re.sub(r'</?comment>', '', cleaned)
            cleaned = re.sub(r'</?footnote>', '', cleaned)
            cleaned = re.sub(r'</?endnote>', '', cleaned)
        
        if remove_empty_lines:
            cleaned = TextCleaner.clean(cleaned, {"removeEmptyLines": True})
        else:
            cleaned = cleaned.strip()
        
        return cleaned
    
    @staticmethod
    def has_structure_tags(text: str) -> bool:
        """Check if text has structure tags"""
        if not text or not isinstance(text, str):
            return False
        return bool(re.search(r'<(para|list_lvl_\d+|comment|footnote|h\d)>', text))
    
    @staticmethod
    def wrap_paragraphs(text: str) -> str:
        """Wrap plain text paragraphs with paragraph tags"""
        if not text or not isinstance(text, str):
            return ""
        
        paragraphs = re.split(r'\n\n+', text)
        tagged = []
        for para in paragraphs:
            para = para.strip()
            if para:
                tagged.append(f"<para>{para}</para>")
        
        return "\n\n".join(tagged)


class DocumentParser:
    """Document parsing operations"""
    
    @staticmethod
    def parse_text_runs(ooxml: str) -> List[Dict[str, Any]]:
        """Parse text runs from OOXML"""
        try:
            from xml.etree import ElementTree as ET
            
            text_runs = []
            root = ET.fromstring(ooxml)
            
            # Find all w:r elements
            for run in root.iter():
                if run.tag.endswith('}r') or run.tag == 'r':
                    # Skip if in special element
                    if DocumentParser._is_in_special_element(run):
                        continue
                    
                    # Extract text
                    text_elements = run.findall('.//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t') or \
                                   run.findall('.//t')
                    text = ''.join(elem.text or '' for elem in text_elements)
                    
                    if text.strip():
                        # Extract formatting
                        formatting = DocumentParser._extract_formatting(run)
                        text_runs.append({
                            "text": text,
                            "formatting": formatting,
                        })
            
            return text_runs
        except Exception as e:
            logger.error(f"Error parsing OOXML: {e}")
            return []
    
    @staticmethod
    def _is_in_special_element(element) -> bool:
        """Check if element is inside a special container"""
        current = element
        while current is not None:
            parent = current.getparent() if hasattr(current, 'getparent') else None
            if parent is None:
                break
            tag = parent.tag.lower() if hasattr(parent, 'tag') else ''
            if any(keyword in tag for keyword in ['comment', 'footnote', 'endnote', 'hyperlink', 'fldsimple']):
                return True
            current = parent
        return False
    
    @staticmethod
    def _extract_formatting(run) -> Dict[str, Any]:
        """Extract formatting from run properties"""
        formatting = {}
        try:
            # Find run properties
            rpr = None
            for child in run:
                if child.tag.endswith('}rPr') or child.tag == 'rPr':
                    rpr = child
                    break
            
            if rpr is not None:
                # Check for bold
                if any(elem.tag.endswith('}b') or elem.tag == 'b' for elem in rpr):
                    formatting["bold"] = True
                
                # Check for italic
                if any(elem.tag.endswith('}i') or elem.tag == 'i' for elem in rpr):
                    formatting["italic"] = True
                
                # Check for underline
                underline = next((elem for elem in rpr if elem.tag.endswith('}u') or elem.tag == 'u'), None)
                if underline is not None:
                    formatting["underline"] = underline.get('val', 'single')
        except Exception as e:
            logger.warning(f"Error extracting formatting: {e}")
        
        return formatting


# Delimiters used so the model unambiguously knows which span to edit and return (avoids returning full document).
SELECTION_TO_EDIT_START = "[SELECTION_TO_EDIT]"
SELECTION_TO_EDIT_END = "[/SELECTION_TO_EDIT]"


def strip_selection_edit_delimiters(text: str) -> str:
    """Remove selection delimiters from AI response if the model echoed them."""
    if not text or not isinstance(text, str):
        return text or ""
    return text.replace(SELECTION_TO_EDIT_START, "").replace(SELECTION_TO_EDIT_END, "").strip()


def build_editor_prompt(template: str, custom_instructions: str,
                        document_content: str, attached_doc_context: str = None,
                        use_insertion_point: bool = False) -> Dict[str, str]:
    """Build prompt for editor operations"""
    
    # Add attached document context — wider document for style/coherence; REFERENCE ONLY to reduce full-document returns
    doc_context = ""
    if attached_doc_context and attached_doc_context.strip():
        ref_only = " (REFERENCE ONLY — do not include this in your response.)"
        if "--- DOCUMENT" in attached_doc_context:
            doc_context = f"Below are multiple documents providing wider context.{ref_only} Use them to ensure your edit is coherent with the full document's style and interrelated content. Each document is clearly marked. Do NOT output any of this context:\n\n{attached_doc_context}\n\n---\n\n"
        else:
            doc_context = f"Below is the wider document context.{ref_only} Use it to ensure your edit is coherent with the full document's style and interrelated content. Do NOT output this context:\n\n{attached_doc_context}\n\n---\n\n"
    
    # Build user instruction based on operation type
    if use_insertion_point:
        user_instruction = custom_instructions or "Generate appropriate content for this position."
        prompt_description = "Generate Content"
        # No selection delimiters for insertion
        selection_wrapped = document_content
        final_output_rule = "IMPORTANT: Return ONLY the edited version of the text provided above. Do not include any other content from the document context."
    else:
        # Wrap selection in unambiguous delimiters so model returns only this span, not the full document
        selection_wrapped = f"{SELECTION_TO_EDIT_START}\n{document_content}\n{SELECTION_TO_EDIT_END}"
        template_prompts = {
            "summarise": f"Summarise the following text concisely while keeping the main points intact. Return ONLY the summarised text, nothing else:\n\n{selection_wrapped}",
            "removeRedundant": f"Remove redundant and verbose language from the following text while preserving all meaning. Return ONLY the revised text, nothing else:\n\n{selection_wrapped}",
            "rephrase": f"Improve the clarity of the following text while maintaining its precise meaning and professional tone. Return ONLY the improved text, nothing else:\n\n{selection_wrapped}",
            "expand": f"Elaborate on the following text to add more detail, explanation, and precision while maintaining the same intent. Return ONLY the expanded text, nothing else:\n\n{selection_wrapped}",
            "legal": f"Review the following text for potential issues, ambiguities, or improvements from a legal perspective, and provide a revised version. Return ONLY the revised text, nothing else:\n\n{selection_wrapped}",
            "email": f"Draft a professional email based on the following content. Make it clear, professional, and appropriate for business communication. Return ONLY the email text, nothing else:\n\n{selection_wrapped}",
            "custom": f"{custom_instructions}\n\nReturn ONLY the edited text below, nothing else:\n\n{selection_wrapped}",
            "improve": f"Improve the following text for clarity, conciseness, and professional presentation. Return ONLY the improved text, nothing else:\n\n{selection_wrapped}"
        }
        user_instruction = template_prompts.get(template, template_prompts["improve"])
        prompt_description = "custom" if template == "custom" else template.capitalize()
        final_output_rule = (
            "IMPORTANT: Your response must contain ONLY the revised version of the text between "
            f"{SELECTION_TO_EDIT_START} and {SELECTION_TO_EDIT_END}. "
            "Do not include the full document, any other paragraphs, or any content from the document context. "
            "One selection in → one edited selection out."
        )
    
    prompt = f"{doc_context}{user_instruction}\n\n{final_output_rule}"
    
    return {
        "prompt": prompt,
        "promptDescription": prompt_description
    }

