"""
Markdown to Word Document Post-Processor

This module provides functionality to convert markdown formatting in AI-generated text
to proper Word document formatting using python-docx library.

Supported markdown formats:
- **bold** -> bold text
- *italic* -> italic text
- `code` -> code formatting
- # Headers -> heading styles
- Lists -> bullet/numbered lists
- Links -> hyperlinks
"""

import re
from typing import List, Tuple, Optional
from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.shared import OxmlElement, qn
from docx.oxml.ns import nsdecls
from docx.oxml import parse_xml
from docx.enum.dml import MSO_THEME_COLOR_INDEX
import io
import base64


class MarkdownProcessor:
    """Handles conversion of markdown formatting to Word document formatting."""
    
    def __init__(self):
        self.document = None
        self.current_paragraph = None
        
    def process_text(self, markdown_text: str) -> str:
        """
        Process markdown text and return cleaned text with markdown removed.
        This is a simple text-only version for cases where you just want to remove markdown.
        """
        if not markdown_text:
            return markdown_text
            
        # Remove markdown formatting while preserving text
        processed_text = markdown_text
        
        # Remove bold formatting
        processed_text = re.sub(r'\*\*(.*?)\*\*', r'\1', processed_text)
        
        # Remove italic formatting
        processed_text = re.sub(r'\*(.*?)\*', r'\1', processed_text)
        
        # Remove code formatting
        processed_text = re.sub(r'`(.*?)`', r'\1', processed_text)
        
        # Remove header formatting
        processed_text = re.sub(r'^#{1,6}\s+', '', processed_text, flags=re.MULTILINE)
        
        # Remove link formatting [text](url) -> text
        processed_text = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', processed_text)
        
        # Remove list markers
        processed_text = re.sub(r'^[\s]*[-*+]\s+', '', processed_text, flags=re.MULTILINE)
        processed_text = re.sub(r'^[\s]*\d+\.\s+', '', processed_text, flags=re.MULTILINE)
        
        # Clean up extra whitespace
        processed_text = re.sub(r'\n\s*\n', '\n\n', processed_text)
        processed_text = processed_text.strip()
        
        return processed_text
    
    def create_word_document(self, markdown_text: str) -> Document:
        """
        Create a Word document with proper formatting from markdown text.
        Returns a python-docx Document object.
        """
        if not markdown_text:
            return Document()
            
        self.document = Document()
        self.current_paragraph = None
        
        # Split text into lines for processing
        lines = markdown_text.split('\n')
        
        for line in lines:
            line = line.strip()
            if not line:
                # Empty line - add paragraph break
                if self.current_paragraph:
                    self.current_paragraph = None
                continue
                
            # Process different markdown elements
            if self._is_header(line):
                self._process_header(line)
            elif self._is_list_item(line):
                self._process_list_item(line)
            else:
                self._process_paragraph(line)
        
        return self.document
    
    def _is_header(self, line: str) -> bool:
        """Check if line is a markdown header."""
        return line.startswith('#')
    
    def _is_list_item(self, line: str) -> bool:
        """Check if line is a list item."""
        return re.match(r'^[\s]*[-*+]\s+', line) or re.match(r'^[\s]*\d+\.\s+', line)
    
    def _process_header(self, line: str):
        """Process markdown header and add to document."""
        # Count header level
        level = 0
        for char in line:
            if char == '#':
                level += 1
            else:
                break
        
        # Extract header text
        header_text = line[level:].strip()
        
        # Create header paragraph
        paragraph = self.document.add_paragraph()
        run = paragraph.add_run(header_text)
        
        # Apply header style based on level
        if level == 1:
            paragraph.style = self.document.styles['Heading 1']
        elif level == 2:
            paragraph.style = self.document.styles['Heading 2']
        elif level == 3:
            paragraph.style = self.document.styles['Heading 3']
        else:
            paragraph.style = self.document.styles['Heading 4']
        
        self.current_paragraph = paragraph
    
    def _process_list_item(self, line: str):
        """Process list item and add to document."""
        # Remove list marker
        if re.match(r'^[\s]*[-*+]\s+', line):
            # Bullet list
            item_text = re.sub(r'^[\s]*[-*+]\s+', '', line)
            paragraph = self.document.add_paragraph(item_text, style='List Bullet')
        else:
            # Numbered list
            item_text = re.sub(r'^[\s]*\d+\.\s+', '', line)
            paragraph = self.document.add_paragraph(item_text, style='List Number')
        
        # Process inline formatting
        self._process_inline_formatting(paragraph)
        self.current_paragraph = paragraph
    
    def _process_paragraph(self, line: str):
        """Process regular paragraph text."""
        paragraph = self.document.add_paragraph()
        self._process_inline_formatting(paragraph, line)
        self.current_paragraph = paragraph
    
    def _process_inline_formatting(self, paragraph, text: str = None):
        """Process inline markdown formatting (bold, italic, code, links)."""
        if text is None:
            # Get text from existing paragraph
            text = paragraph.text
            # Clear existing text
            for run in paragraph.runs:
                run.text = ""
        
        # Split text by markdown patterns
        parts = self._split_by_markdown(text)
        
        for part_type, part_text in parts:
            if part_type == 'bold':
                run = paragraph.add_run(part_text)
                run.bold = True
            elif part_type == 'italic':
                run = paragraph.add_run(part_text)
                run.italic = True
            elif part_type == 'code':
                run = paragraph.add_run(part_text)
                run.font.name = 'Courier New'
                run.font.size = Pt(10)
            elif part_type == 'link':
                # Extract link text and URL
                match = re.match(r'\[([^\]]+)\]\(([^)]+)\)', part_text)
                if match:
                    link_text, url = match.groups()
                    run = paragraph.add_run(link_text)
                    self._add_hyperlink(paragraph, url, link_text)
                else:
                    paragraph.add_run(part_text)
            else:
                paragraph.add_run(part_text)
    
    def _split_by_markdown(self, text: str) -> List[Tuple[str, str]]:
        """Split text by markdown patterns and return (type, text) tuples."""
        parts = []
        current_pos = 0
        
        # Find all markdown patterns
        patterns = [
            (r'\*\*(.*?)\*\*', 'bold'),
            (r'\*(.*?)\*', 'italic'),
            (r'`(.*?)`', 'code'),
            (r'\[([^\]]+)\]\([^)]+\)', 'link')
        ]
        
        # Sort patterns by position in text
        matches = []
        for pattern, pattern_type in patterns:
            for match in re.finditer(pattern, text):
                matches.append((match.start(), match.end(), pattern_type, match.group()))
        
        matches.sort(key=lambda x: x[0])
        
        # Build parts list
        for start, end, pattern_type, match_text in matches:
            # Add text before match
            if start > current_pos:
                parts.append(('text', text[current_pos:start]))
            
            # Add match
            parts.append((pattern_type, match_text))
            current_pos = end
        
        # Add remaining text
        if current_pos < len(text):
            parts.append(('text', text[current_pos:]))
        
        return parts
    
    def _add_hyperlink(self, paragraph, url: str, text: str):
        """Add a hyperlink to a paragraph."""
        # Create the w:hyperlink tag
        hyperlink = OxmlElement('w:hyperlink')
        hyperlink.set(qn('r:id'), 'rId1')  # You might need to manage relationship IDs properly
        
        # Create the w:r element
        new_run = OxmlElement('w:r')
        rPr = OxmlElement('w:rPr')
        
        # Join all the xml elements together
        new_run.append(rPr)
        new_run.text = text
        hyperlink.append(new_run)
        
        # Create a new Run object and add the hyperlink into it
        r = paragraph.add_run()
        r._r.append(hyperlink)
        
        # A workaround for the hyperlink style
        r.font.color.theme_color = MSO_THEME_COLOR_INDEX.HYPERLINK
        r.font.underline = True


def process_ai_output(ai_text: str, output_format: str = "text") -> str:
    """
    Main function to process AI output and convert markdown to desired format.
    
    Args:
        ai_text: The AI-generated text containing markdown
        output_format: "text" (remove markdown) or "word" (create Word document)
    
    Returns:
        Processed text or base64 encoded Word document
    """
    processor = MarkdownProcessor()
    
    if output_format == "text":
        # Simple text processing - remove markdown
        return processor.process_text(ai_text)
    
    elif output_format == "word":
        # Create Word document
        doc = processor.create_word_document(ai_text)
        
        # Save to bytes
        doc_bytes = io.BytesIO()
        doc.save(doc_bytes)
        doc_bytes.seek(0)
        
        # Convert to base64 for transmission
        return base64.b64encode(doc_bytes.getvalue()).decode('utf-8')
    
    else:
        raise ValueError(f"Unsupported output format: {output_format}")


def detect_markdown(text: str) -> bool:
    """
    Detect if text contains markdown formatting.
    
    Args:
        text: Text to check for markdown
    
    Returns:
        True if markdown is detected, False otherwise
    """
    if not text:
        return False
    
    markdown_patterns = [
        r'\*\*.*?\*\*',  # Bold
        r'\*.*?\*',      # Italic
        r'`.*?`',        # Code
        r'^#{1,6}\s+',   # Headers
        r'\[.*?\]\(.*?\)', # Links
        r'^[\s]*[-*+]\s+', # Bullet lists
        r'^[\s]*\d+\.\s+'  # Numbered lists
    ]
    
    for pattern in markdown_patterns:
        if re.search(pattern, text, re.MULTILINE):
            return True
    
    return False


# Example usage and testing
if __name__ == "__main__":
    # Test markdown detection
    test_text = """
    # Sample Document
    
    This is a **bold** text and this is *italic* text.
    
    Here's some `code` formatting.
    
    - Bullet point 1
    - Bullet point 2
    
    1. Numbered item 1
    2. Numbered item 2
    
    [Link text](https://example.com)
    """
    
    print("Markdown detected:", detect_markdown(test_text))
    
    # Test text processing
    processed_text = process_ai_output(test_text, "text")
    print("\nProcessed text:")
    print(processed_text)
    
    # Test Word document creation
    try:
        doc_base64 = process_ai_output(test_text, "word")
        print(f"\nWord document created (base64): {len(doc_base64)} characters")
    except Exception as e:
        print(f"Error creating Word document: {e}")
