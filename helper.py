from azure.ai.documentintelligence import DocumentIntelligenceClient
from azure.ai.documentintelligence.models import AnalyzeDocumentRequest, DocumentContentFormat, AnalyzeResult
from azure.core.credentials import AzureKeyCredential
from email import policy
from email.parser import BytesParser
import io
import logging
import tempfile
import os

logger = logging.getLogger(__name__)


# Initialize Azure Document Intelligence client
endpoint = os.getenv("AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT")
key = os.getenv("AZURE_DOCUMENT_INTELLIGENCE_KEY")

client = None
if endpoint and key:
    client = DocumentIntelligenceClient(
        endpoint=endpoint,
        credential=AzureKeyCredential(key)
    )
else:
    logger.warning(
        "Azure Document Intelligence not configured. "
        "Set AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT and AZURE_DOCUMENT_INTELLIGENCE_KEY."
    )

def get_content(file_bytes):
    try:
        if client is None:
            raise RuntimeError("Azure Document Intelligence client is not initialized. Check environment variables.")
        poller = client.begin_analyze_document(
            "prebuilt-layout",
            AnalyzeDocumentRequest(bytes_source=file_bytes),
            output_content_format=DocumentContentFormat.MARKDOWN,
        )

        result: AnalyzeResult = poller.result()

        return result.content
    except Exception as e:
        raise e

def extract_text_from_txt(file_bytes: bytes) -> str:
    try:
        return file_bytes.decode("utf-8", errors="ignore")
    except Exception:
        # Fallback to latin-1 if utf-8 fails badly
        return file_bytes.decode("latin-1", errors="ignore")

def extract_text_from_pdf(file_path: str) -> str:
    """Extract text from PDF using PyMuPDF (pymupdf4llm). Optimized for LLM/RAG."""
    try:
        import pymupdf4llm
        return pymupdf4llm.to_markdown(file_path)
    except Exception as e:
        raise RuntimeError(f"PyMuPDF extraction failed: {e}")

def extract_text_from_pptx(file_bytes: bytes) -> str:
    try:
        from pptx import Presentation  # type: ignore
    except Exception:
        # If python-pptx is unavailable, fallback to ADI path by raising
        raise RuntimeError("python-pptx not installed for PPTX extraction")

    try:
        prs = Presentation(io.BytesIO(file_bytes))
        parts = []
        for slide in prs.slides:
            # Slide title
            if slide.shapes.title and slide.shapes.title.text:
                parts.append(slide.shapes.title.text)
            # All shapes with text
            for shape in slide.shapes:
                if hasattr(shape, "text_frame") and shape.text_frame:
                    text = "\n".join([p.text for p in shape.text_frame.paragraphs if p.text])
                    if text:
                        parts.append(text)
                # Tables
                if hasattr(shape, "table") and shape.table:
                    for row in shape.table.rows:
                        for cell in row.cells:
                            if cell.text:
                                parts.append(cell.text)
        return "\n\n".join([p for p in parts if p and p.strip()])
    except Exception as exc:
        # Propagate to caller to try ADI
        raise RuntimeError(f"PPTX extraction failed: {exc}")

def process_eml(eml_path):
    # Parse .eml file
    with open(eml_path, 'rb') as f:
        msg = BytesParser(policy=policy.default).parse(f)

    # Extract headers
    email_from = msg['from']
    email_to = msg['to']
    email_subject = msg['subject']

    # Extract HTML body
    email_body = None
    for part in msg.walk():
        if part.get_content_type() == "text/html":
            email_body = part.get_content()
            break
    
    extracted_text = ""
    extracted_text = f"""
        From: {email_from}\n
        To: {email_to}\n
        Subject: {email_subject}\n
        Body (HTML): {email_body}\n\n\n
        Attachments:\n
    """

    # Process attachments
    for part in msg.iter_attachments():
        filename = part.get_filename()
        if not filename:
            continue
        try:
            ext = filename.split('.')[-1].lower()
            # Support common formats: try native extraction for simple text/pptx; else ADI
            if ext in ['pdf', 'docx', 'pptx', 'xls', 'xlsx', 'xlsm', 'txt', 'jpg', 'jpeg', 'png']:
                attachment_bytes = part.get_payload(decode=True)
                try:
                    if ext == 'txt':
                        content = extract_text_from_txt(attachment_bytes)
                    elif ext == 'pptx':
                        try:
                            content = extract_text_from_pptx(attachment_bytes)
                        except Exception:
                            # fallback to ADI if local pptx extraction unavailable
                            content = get_content(attachment_bytes)
                    else:
                        content = get_content(attachment_bytes)
                    extracted_text += f"Content of {filename}:\n{content}\n\n"
                except Exception as inner:
                    # Best-effort: append error info for visibility
                    extracted_text += f"Content of {filename}:\n[Extraction error: {inner}]\n\n"
        except Exception as e:
            print(e)

    return extracted_text


def process_document_from_path(file_path: str, filename: str, content_type: str = None) -> str:
    """
    Extract text from a file already on disk (e.g. temp file).
    Same logic as process_document but takes path + metadata so it can be run in a background task.
    Caller is responsible for deleting the file when done.
    """
    logger.info(f"[upload] process_document_from_path: {filename} (path={file_path}, content_type={content_type})")
    ext = os.path.splitext(filename)[1].lower()
    if file_path.endswith(".eml"):
        out = process_eml(file_path)
        logger.info(f"[upload] Extracted {len(out)} chars from {filename} (eml)")
        return out
    with open(file_path, "rb") as f:
        file_bytes = f.read()
    logger.info(f"[upload] Read {len(file_bytes)} bytes from {filename}, extracting text (ext={ext})")
    try:
        if ext in [".txt", "txt"]:
            out = extract_text_from_txt(file_bytes)
        elif ext in [".pdf", "pdf"]:
            try:
                out = extract_text_from_pdf(file_path)
            except Exception:
                out = get_content(file_bytes)
        elif ext in [".pptx", "pptx"]:
            try:
                out = extract_text_from_pptx(file_bytes)
            except Exception:
                out = get_content(file_bytes)
        else:
            out = get_content(file_bytes)
        logger.info(f"[upload] Extracted {len(out)} chars from {filename}")
        return out
    except Exception:
        out = get_content(file_bytes)
        logger.info(f"[upload] Extracted {len(out)} chars from {filename} (fallback)")
        return out


async def process_document(file):
    ext = os.path.splitext(file.filename)[1].lower()
    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        contents = await file.read()
        tmp.write(contents)
        tmp_path = tmp.name

    file_path = tmp_path
    try:
        return process_document_from_path(file_path, file.filename, getattr(file, "content_type", None))
    except Exception as e:
        raise e
    finally:
        os.remove(tmp_path)