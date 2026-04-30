"""
Strip <save_memory ...>...</save_memory> from model-visible text (all attribute variants).
"""

import re

STRIP_SAVE_MEMORY_BLOCKS = re.compile(
    r"<save_memory\b[^>]*>.*?</save_memory>",
    re.DOTALL | re.IGNORECASE,
)

SAVE_MEMORY_OPEN_RE = re.compile(r"<save_memory(\s[^>]*)?>", re.IGNORECASE)


def strip_save_memory_blocks(text: str) -> str:
    if not text:
        return text
    return STRIP_SAVE_MEMORY_BLOCKS.sub("", text)


def parse_save_memory_attributes(attr_segment: str | None) -> tuple[str, str]:
    """
    Parse type= and scope= from the opening tag attribute string.
    Returns (memory_type, memory_scope) as raw strings (may be empty).
    """
    if not attr_segment:
        return "", ""
    attrs = attr_segment.strip()
    out_type = ""
    out_scope = ""
    for key in ("type", "scope"):
        m = re.search(
            rf"\b{key}\s*=\s*[\"']([^\"']*)[\"']",
            attrs,
            re.IGNORECASE,
        )
        if m:
            val = (m.group(1) or "").strip()
            if key == "type":
                out_type = val
            else:
                out_scope = val
    return out_type, out_scope
