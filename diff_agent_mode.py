"""
Post-process agent (mixed) AI output into tracked-change-style cards.

Parses the three operation types from the AI response:
- Full delete: <ID><delete></delete> -> red strikethrough of original paragraph
- Full insert: <preceding_ID><insertion>...</insertion> -> blue underlined
- Modification: <ID><modified>...</modified> -> diff original vs modified via diff-match-patch

Returns a list of cards suitable for frontend display (deletion = red strikethrough,
insertion = blue underlined).
"""

import re
import logging
from typing import List, Dict, Any, Optional

logger = logging.getLogger(__name__)

try:
    from diff_match_patch import diff_match_patch
    _DMP_AVAILABLE = True
except ImportError:
    try:
        from diffmatchpatch import diff_match_patch
        _DMP_AVAILABLE = True
    except ImportError:
        _DMP_AVAILABLE = False


# Operation type constants for frontend
OP_FULL_DELETE = "full_delete"
OP_FULL_INSERT = "full_insert"
OP_MODIFICATION = "modification"

# Span types for display
SPAN_DELETION = "deletion"
SPAN_INSERTION = "insertion"
SPAN_EQUAL = "equal"


def normalize_paragraph_map(
    raw_paragraph_map: Optional[Dict[str, Any]]
) -> tuple[Dict[str, str], Dict[str, str]]:
    """
    Normalize paragraph_map payload into text and hash maps.

    Accepts both supported formats:
    - {paragraph_id: "original text"}
    - {paragraph_id: {"text": "original text", "hash": "abcd..."}}
    """
    raw_paragraph_map = raw_paragraph_map or {}
    paragraph_text_map: Dict[str, str] = {}
    paragraph_hash_map: Dict[str, str] = {}

    for para_id, value in raw_paragraph_map.items():
        if isinstance(value, dict):
            paragraph_text_map[para_id] = str(value.get("text", ""))
            supplied_hash = value.get("hash")
            if isinstance(supplied_hash, str) and supplied_hash:
                paragraph_hash_map[para_id] = supplied_hash
        else:
            paragraph_text_map[para_id] = str(value)

    return paragraph_text_map, paragraph_hash_map


def validate_paragraph_map_hashes(
    paragraph_text_map: Dict[str, str],
    paragraph_hash_map: Dict[str, str],
    base_state: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Validate paragraph text against expected hashes.

    Hash source priority:
    1) base_state.paragraphs[].hash
    2) paragraph_hash_map from request payload
    """
    from shared.utils.fingerprint import compute_paragraph_hash, validate_paragraph_hash

    expected_hashes: Dict[str, str] = {}
    if base_state and "paragraphs" in base_state:
        for para in base_state.get("paragraphs", []):
            if isinstance(para, dict) and para.get("id") and para.get("hash"):
                expected_hashes[str(para["id"])] = str(para["hash"])
    else:
        expected_hashes = dict(paragraph_hash_map)

    validation_details: List[Dict[str, Any]] = []
    mismatched: List[str] = []

    for para_id, text in paragraph_text_map.items():
        expected_hash = expected_hashes.get(para_id)
        if expected_hash:
            is_valid = validate_paragraph_hash(text, expected_hash)
            current_hash = compute_paragraph_hash(text)
            validation_details.append({
                "paragraph_id": para_id,
                "hash_match": is_valid,
                "expected_hash": expected_hash,
                "current_hash": current_hash,
            })
            if not is_valid:
                mismatched.append(para_id)
        else:
            validation_details.append({
                "paragraph_id": para_id,
                "hash_match": True,
                "current_hash": compute_paragraph_hash(text),
            })

    return {
        "all_valid": len(mismatched) == 0,
        "details": validation_details,
        "mismatched_paragraphs": mismatched,
    }


def _parse_agent_edits(message_text: str) -> List[Dict[str, Any]]:
    """
    Extract edit operations from AI message text.
    Returns list of dicts: { "op", "paragraph_id", "content", "position", "end" } (position/end for segment building).

    Tag patterns handled (with optional attributes on the outer tag):
      <para-N ...><delete></delete>   <list-N ...><delete></delete>   <para-N ...><delete/>
      <para-N ...><modified>...</modified>   <list-N ...><modified>...</modified>
      <para-N ...><insertion ...>...</insertion>   <list-N ...><insertion ...>...</insertion>
      <para-start><insertion ...>...</insertion>
    """
    if not message_text or not message_text.strip():
        return []

    raw = message_text
    results = []

    # Unified ID pattern: para-N (with optional attrs), para-start, list-N, or list-start
    _ID = r"(para-(?:\d+|start)|list-(?:\d+|start))"

    # Full delete: <ID ...><delete></delete> or <ID ...><delete/>
    for m in re.finditer(rf"<{_ID}[^>]*>\s*<delete>\s*</delete>\s*", raw, re.IGNORECASE):
        results.append({
            "op": OP_FULL_DELETE,
            "paragraph_id": m.group(1),
            "content": None,
            "position": m.start(),
            "end": m.end(),
        })
    for m in re.finditer(rf"<{_ID}[^>]*>\s*<delete\s*/>\s*", raw, re.IGNORECASE):
        results.append({
            "op": OP_FULL_DELETE,
            "paragraph_id": m.group(1),
            "content": None,
            "position": m.start(),
            "end": m.end(),
        })

    # Modification: <ID ...><modified ...>...</modified>
    for m in re.finditer(
        rf"<{_ID}[^>]*>\s*<modified([^>]*)>([\s\S]*?)</modified>\s*", raw, re.IGNORECASE
    ):
        results.append({
            "op": OP_MODIFICATION,
            "paragraph_id": m.group(1),
            "content": m.group(3).strip(),
            "position": m.start(),
            "end": m.end(),
        })

    # Full insert: <ID ...><insertion ...>...</insertion>
    for m in re.finditer(
        rf"<{_ID}[^>]*>\s*<insertion([^>]*)>([\s\S]*?)</insertion>\s*", raw, re.IGNORECASE
    ):
        attrs_str = m.group(2).strip()
        list_level = None
        num_id = None
        if attrs_str:
            # list_level=Z (current format, quotes optional) with listLevel as fallback
            lv = re.search(r'list_level\s*=\s*["\']?(\d+)["\']?', attrs_str, re.IGNORECASE)
            if not lv:
                lv = re.search(r'listLevel\s*=\s*["\'](\d+)["\']', attrs_str, re.IGNORECASE)
            ni = re.search(r'numId\s*=\s*["\'](\d+)["\']', attrs_str, re.IGNORECASE)
            if lv:
                list_level = int(lv.group(1))
            if ni:
                num_id = int(ni.group(1))
        results.append({
            "op": OP_FULL_INSERT,
            "paragraph_id": m.group(1),  # preceding_id
            "content": m.group(3).strip(),
            "position": m.start(),
            "end": m.end(),
            "list_level": list_level,
            "num_id": num_id,
        })

    # Sort by position in message to preserve order
    results.sort(key=lambda x: x["position"])
    return results


# DIFF_EQUAL = 0, DIFF_DELETE = -1, DIFF_INSERT = 1
DIFF_EQUAL = 0
DIFF_DELETE = -1
DIFF_INSERT = 1

# Max characters of context to show before/after the change in modification cards
MODIFICATION_CONTEXT_MAX_CHARS = 120

# Diff type constants matching text_calculation calculator
_CALC_EQUAL = 0
_CALC_DELETE = -1
_CALC_INSERT = 1


def _spans_from_calculator(original: str, modified: str) -> tuple[List[Dict[str, str]], str, str]:
    """
    Use the same text_calculation calculator as the editor/agent apply path so the card
    shows micro-level insertions and deletions (refined replace pairs, word-based fallback).
    Returns (display_spans, context_before, context_after). Falls back to _diff_to_spans_with_context on failure.
    """
    try:
        from services.text_calculation.calculator import get_calculator
        calculator = get_calculator()
        result = calculator.calculate_diffs(
            original_text=original or "",
            processed_text=modified or "",
            run_boundaries=None,
        )
        operations = result.get("operations") or []
    except Exception as e:
        logger.debug("Calculator unavailable for card display, using dmp fallback: %s", e)
        return _diff_to_spans_with_context(original, modified)

    if not operations:
        return _diff_to_spans_with_context(original, modified)

    # Build display_spans with equal/deletion/insertion in order so the UI shows the full paragraph (equal in black).
    display_spans: List[Dict[str, str]] = []
    for op in operations:
        op_type = op.get("type", _CALC_EQUAL)
        text = op.get("text") or ""
        if not text:
            continue
        if op_type == _CALC_EQUAL:
            display_spans.append({"type": SPAN_EQUAL, "text": text})
        elif op_type == _CALC_DELETE:
            display_spans.append({"type": SPAN_DELETION, "text": text})
        elif op_type == _CALC_INSERT:
            display_spans.append({"type": SPAN_INSERTION, "text": text})

    if not display_spans:
        return _diff_to_spans_with_context(original, modified)

    # No separate context; full paragraph is in display_spans
    return display_spans, "", ""


def _diff_to_spans(original: str, modified: str) -> List[Dict[str, str]]:
    """
    Use diff-match-patch to compute deletion/insertion spans for modification.
    Returns list of { "type": "deletion"|"insertion", "text": str }.
    """
    if not _DMP_AVAILABLE:
        # Fallback: treat whole original as deletion and whole modified as insertion
        spans = []
        if original and original.strip():
            spans.append({"type": SPAN_DELETION, "text": original.strip()})
        if modified and modified.strip():
            spans.append({"type": SPAN_INSERTION, "text": modified.strip()})
        return spans

    dmp = diff_match_patch()
    dmp.Diff_Timeout = 2.0
    diffs = dmp.diff_main(original or "", modified or "")
    dmp.diff_cleanupSemantic(diffs)

    spans = []
    for (op, text) in diffs:
        if not text:
            continue
        if op == DIFF_DELETE:
            spans.append({"type": SPAN_DELETION, "text": text})
        elif op == DIFF_INSERT:
            spans.append({"type": SPAN_INSERTION, "text": text})
    return spans


def _diff_to_spans_with_context(
    original: str, modified: str
) -> tuple[List[Dict[str, str]], str, str]:
    """
    Like _diff_to_spans but also returns context_before and context_after from
    the unchanged segments at the start and end of the diff (for modification card UX).
    Returns (display_spans, context_before, context_after).
    """
    if not _DMP_AVAILABLE:
        spans = _diff_to_spans(original, modified)
        return spans, "", ""

    dmp = diff_match_patch()
    dmp.Diff_Timeout = 2.0
    diffs = dmp.diff_main(original or "", modified or "")
    dmp.diff_cleanupSemantic(diffs)

    # Full paragraph in order: equal (black), deletion (red), insertion (blue)
    spans = []
    for (op, text) in diffs:
        if not text:
            continue
        if op == DIFF_EQUAL:
            spans.append({"type": SPAN_EQUAL, "text": text})
        elif op == DIFF_DELETE:
            spans.append({"type": SPAN_DELETION, "text": text})
        elif op == DIFF_INSERT:
            spans.append({"type": SPAN_INSERTION, "text": text})

    return spans, "", ""


def build_tracked_change_cards(
    message_text: str,
    paragraph_map: Dict[str, str],
) -> List[Dict[str, Any]]:
    """
    Parse agent output and build tracked change cards for frontend.

    Args:
        message_text: Full AI response (may contain conversation + edit tags).
        paragraph_map: Map paragraph_id -> original text, e.g. {"para-0": "...", "list-0": "..."}.

    Returns:
        List of cards; each card uses paragraph_id (para-N or list-N) for frontend apply.
    """
    paragraph_map = paragraph_map or {}
    # For full_insert: assign insert_sequence per preceding_id so apply order is unambiguous
    edits = _parse_agent_edits(message_text)
    cards = []
    insert_sequence_by_preceding: Dict[str, int] = {}

    for e in edits:
        op = e["op"]
        para_id = e["paragraph_id"]
        content = e.get("content")
        original_text = paragraph_map.get(para_id) or ""

        if op == OP_FULL_DELETE:
            if not original_text and content is None:
                original_text = "(paragraph deleted)"
            display_spans = [{"type": SPAN_DELETION, "text": original_text.strip() or "(empty)"}]
            cards.append({
                "paragraph_id": para_id,
                "operation": OP_FULL_DELETE,
                "preceding_id": None,
                "display_spans": display_spans,
                "original_text": original_text.strip() or "",
            })

        elif op == OP_FULL_INSERT:
            insert_text = (content or "").strip() or "(new content)"
            display_spans = [{"type": SPAN_INSERTION, "text": insert_text}]
            seq = insert_sequence_by_preceding.get(para_id, 0)
            insert_sequence_by_preceding[para_id] = seq + 1
            card = {
                "paragraph_id": para_id,
                "operation": OP_FULL_INSERT,
                "preceding_id": para_id,
                "display_spans": display_spans,
                "insert_sequence": seq,
            }
            list_level = e.get("list_level")
            num_id = e.get("num_id")
            if list_level is not None or num_id is not None:
                card["list_level"] = list_level
                card["num_id"] = num_id
            cards.append(card)

        elif op == OP_MODIFICATION:
            modified_text = content or ""
            display_spans, context_before, context_after = _spans_from_calculator(
                original_text, modified_text
            )
            if not display_spans:
                display_spans = [{"type": SPAN_INSERTION, "text": modified_text or "(no change)"}]
            cards.append({
                "paragraph_id": para_id,
                "operation": OP_MODIFICATION,
                "preceding_id": None,
                "display_spans": display_spans,
                "original_text": original_text.strip() or "",
                "modified_text": (modified_text or "").strip() or "",
                "context_before": context_before,
                "context_after": context_after,
            })

    logger.info("build_tracked_change_cards: parsed %d edits into %d cards", len(edits), len(cards))
    return cards


# Regex to strip paragraph and list ID tags (with optional attributes) from display text
_STRIP_PARA_TAGS_RE = re.compile(r"</?(?:para-(?:\d+|start)|list-(?:\d+|start))[^>]*>\s*", re.IGNORECASE)

# Regexes to strip full edit tags (when no edits were parsed, so user never sees raw tags)
_STRIP_INSERTION_RE = re.compile(r"<insertion[^>]*>[\s\S]*?</insertion>\s*", re.IGNORECASE)
_STRIP_MODIFIED_RE = re.compile(r"<modified[^>]*>[\s\S]*?</modified>\s*", re.IGNORECASE)
_STRIP_DELETE_RE = re.compile(r"<delete[^>]*>\s*</delete>\s*|<delete\s*/>\s*", re.IGNORECASE)


def _strip_para_tags(text: str) -> str:
    """Remove paragraph ID tags from text for display-only purposes."""
    if not text:
        return text
    return _STRIP_PARA_TAGS_RE.sub("", text).strip() or ""


def _strip_all_edit_tags(text: str) -> str:
    """Remove all edit-related tags (para, insertion, modified, delete) so raw tags never appear in UI."""
    if not text:
        return text
    t = _STRIP_PARA_TAGS_RE.sub("", text)
    t = _STRIP_INSERTION_RE.sub("", t)
    t = _STRIP_MODIFIED_RE.sub("", t)
    t = _STRIP_DELETE_RE.sub("", t)
    return t.strip() or ""


def build_display_segments(
    message_text: str,
    paragraph_map: Dict[str, str],
) -> List[Dict[str, Any]]:
    """
    Build a list of segments for inline display in the chat UI.
    Edit tags are replaced by a single card_placeholder per edit (no raw tags or inline
    diff in the message). Text segments have paragraph ID tags stripped so the user
    never sees </para-N> or <para-N>. The tracked-change card shows the integrated
    diff inside the card only.
    """
    paragraph_map = paragraph_map or {}
    edits = _parse_agent_edits(message_text)
    if not edits:
        cleaned = _strip_all_edit_tags(message_text) if message_text else ""
        return [{"type": "text", "text": cleaned}] if cleaned else []

    cards = []
    for e in edits:
        op = e["op"]
        para_id = e["paragraph_id"]
        content = e.get("content")

        if op == OP_FULL_DELETE:
            original_text = paragraph_map.get(para_id) or ""
            if not original_text and content is None:
                original_text = "(paragraph deleted)"
            display_spans = [{"type": SPAN_DELETION, "text": original_text.strip() or "(empty)"}]
            cards.append({"display_spans": display_spans})
        elif op == OP_FULL_INSERT:
            insert_text = (content or "").strip() or "(new content)"
            cards.append({"display_spans": [{"type": SPAN_INSERTION, "text": insert_text}]})
        elif op == OP_MODIFICATION:
            original_text = paragraph_map.get(para_id) or ""
            modified_text = content or ""
            display_spans = _diff_to_spans(original_text, modified_text)
            if not display_spans:
                display_spans = [{"type": SPAN_INSERTION, "text": modified_text or "(no change)"}]
            cards.append({"display_spans": display_spans})

    segments: List[Dict[str, Any]] = []
    pos = 0
    for card_index, (e, card) in enumerate(zip(edits, cards)):
        start, end = e["position"], e["end"]
        para_id = e.get("paragraph_id")
        if start > pos:
            segment_text = _strip_para_tags(message_text[pos:start])
            if segment_text:
                segments.append({"type": "text", "text": segment_text})
        # Emit a single card placeholder so the UI shows only the card, not inline diff
        seg: Dict[str, Any] = {"type": "card_placeholder", "card_index": card_index}
        if para_id:
            seg["paragraph_id"] = para_id
        segments.append(seg)
        pos = end
    if pos < len(message_text):
        tail = _strip_para_tags(message_text[pos:])
        if tail:
            segments.append({"type": "text", "text": tail})

    return segments
