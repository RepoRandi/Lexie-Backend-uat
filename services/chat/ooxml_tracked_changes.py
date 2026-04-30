"""
Extract original (cleaned) and modified (accepted) text from Word body OOXML when document has tracked changes.
Used by chat document context only; editor flow is unaffected.

Revision semantics follow Open XML: accept = remove w:del / collapse w:ins;
reject = remove w:ins / collapse w:del. See:
https://learn.microsoft.com/en-us/previous-versions/office/developer/office-2007/ee836138(v=office.12)
This implementation handles the common w:ins, w:del, and w:delText elements for paragraph/run content;
the full spec defines 40+ revision elements (moveFrom, moveTo, cellDel, etc.) for full fidelity.
"""

import re
import xml.etree.ElementTree as ET
from typing import Tuple, Optional
from shared.config.logger import get_logger

logger = get_logger(__name__)

# Word OOXML namespace (WordprocessingML)
W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
NS_MAP = {"w": W_NS}


def _strip_ns(tag: str) -> str:
    """Return local name of tag (without namespace)."""
    if tag and "}" in tag:
        return tag.split("}", 1)[1]
    return tag or ""


def _collect_text_under(
    elem: ET.Element,
    text_parts: list,
    inside_ins: bool,
    inside_del: bool,
    include_ins: bool,
    include_del: bool,
) -> None:
    """
    Walk tree and collect text from w:t and w:delText.
    Follows Open XML revision semantics (see Microsoft docs on accepting/rejecting revisions):
    - Accept revisions: remove w:del (and descendants), collapse w:ins (promote children).
    - Reject revisions: remove w:ins (and descendants), collapse w:del (promote children so deleted text shows).
    - include_ins=True, include_del=False -> accepted (accept all): include insertions, exclude deletions.
    - include_ins=False, include_del=True -> cleaned (reject all): exclude insertions, include deleted content.
    """
    local = _strip_ns(elem.tag)
    if local == "ins":
        inside_ins = True
    elif local == "del":
        inside_del = True
    elif local == "t":
        if inside_del:
            if include_del:
                if elem.text:
                    text_parts.append(elem.text)
        else:
            if not inside_ins or include_ins:
                if elem.text:
                    text_parts.append(elem.text)
        if elem.tail:
            text_parts.append(elem.tail)
        return
    elif local == "delText":
        if include_del and inside_del:
            if elem.text:
                text_parts.append(elem.text)
        if elem.tail:
            text_parts.append(elem.tail)
        return

    if elem.text:
        text_parts.append(elem.text)
    for child in elem:
        _collect_text_under(child, text_parts, inside_ins, inside_del, include_ins, include_del)
        if child.tail:
            text_parts.append(child.tail)
    return


def _extract_paragraph_text(elem: ET.Element, include_ins: bool, include_del: bool) -> str:
    parts: list = []
    _collect_text_under(elem, parts, False, False, include_ins, include_del)
    return "".join(parts)


def extract_tracked_change_versions(ooxml: str) -> Tuple[Optional[str], Optional[str], bool]:
    """
    Parse Word body OOXML and return (cleaned_text, accepted_text, has_revisions).
    Uses Open XML revision semantics: accept = remove w:del / collapse w:ins;
    reject = remove w:ins / collapse w:del (see Microsoft docs on accepting revisions).
    - cleaned_text: document with all tracked changes rejected (original; deleted text shown, insertions hidden).
    - accepted_text: document with all tracked changes accepted (modified; insertions shown, deleted text hidden).
    - has_revisions: True if any w:ins or w:del was found.
    On parse error returns (None, None, False).
    """
    if not ooxml or not ooxml.strip():
        return None, None, False
    ooxml = ooxml.strip()
    # Word getOoxml() may return a fragment; wrap in root if needed so we have a single root
    if not ooxml.startswith("<"):
        return None, None, False
    try:
        root = ET.fromstring(ooxml)
    except ET.ParseError as e:
        logger.warning(f"OOXML parse error: {e}")
        return None, None, False
    # Register namespace so findall works with {uri}local
    ET.register_namespace("w", W_NS)
    # Find body: might be root or under a wrapper
    body = root
    if _strip_ns(root.tag) != "body":
        bodies = root.findall(f".//{{{W_NS}}}body")
        if bodies:
            body = bodies[0]
        else:
            # Maybe root is w:body with ns in tag
            for elem in root.iter():
                if _strip_ns(elem.tag) == "body":
                    body = elem
                    break
    if _strip_ns(body.tag) != "body":
        logger.warning("OOXML: no w:body found")
        return None, None, False

    has_ins = any(_strip_ns(e.tag) == "ins" for e in body.iter())
    has_del = any(_strip_ns(e.tag) == "del" for e in body.iter())
    has_revisions = has_ins or has_del

    cleaned_paragraphs: list = []
    accepted_paragraphs: list = []
    for p in body:
        if _strip_ns(p.tag) != "p":
            continue
        # Reject all: show deleted content (collapse w:del), hide insertions (remove w:ins)
        cleaned_paragraphs.append(_extract_paragraph_text(p, include_ins=False, include_del=True))
        accepted_paragraphs.append(_extract_paragraph_text(p, include_ins=True, include_del=False))

    def normalize(paragraphs: list) -> str:
        joined = "\n".join(p.strip() for p in paragraphs if p)
        # Normalize whitespace
        joined = re.sub(r"[ \t]+", " ", joined)
        joined = re.sub(r"\n{3,}", "\n\n", joined)
        return joined.strip()

    cleaned_text = normalize(cleaned_paragraphs)
    accepted_text = normalize(accepted_paragraphs)
    return cleaned_text, accepted_text, has_revisions
