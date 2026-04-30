from typing import List, Dict, Any
import json


HEADER = (
    "These are useful chunks from the user's uploaded documents. "
    "Use them as context and ground your answers in them where appropriate.\n\n"
)


def build_context_payload(chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Build a structured payload that is plug-and-play for downstream use.

    Returns a dict with:
      - format: version tag for consumers
      - header: the preamble string
      - chunks: normalized list of {index, text, score, metadata}
      - compiled: single string for direct LLM prompting
    """
    normalized: List[Dict[str, Any]] = []
    lines: List[str] = [HEADER]

    for i, ch in enumerate(chunks, start=1):
        text = (ch.get("text") or "").strip()
        score = ch.get("score")
        metadata = ch.get("metadata") or {}
        normalized.append({
            "index": i,
            "text": text,
            "score": score,
            "metadata": metadata,
        })
        lines.append(f"<chunk {i}>:\n{text}\n")

    compiled = "\n".join(lines)
    return {
        "format": "compiled_context_v1",
        "header": HEADER,
        "chunks": normalized,
        "compiled": compiled,
        "chunk_count": len(normalized),
    }


def build_context_prompt(chunks: List[Dict[str, Any]]) -> str:
    """Backward-compatible string builder (returns the compiled prompt)."""
    return build_context_payload(chunks)["compiled"]


def build_context_messages(chunks: List[Dict[str, Any]], user_prompt: str) -> List[Dict[str, str]]:
    """
    Build a generic chat messages list: system + user, ready for most chat APIs.
    """
    payload = build_context_payload(chunks)
    return [
        {"role": "system", "content": payload["header"]},
        {"role": "user", "content": payload["compiled"] + "\n\nUser prompt:\n" + user_prompt},
    ]


def build_context_payload_json(chunks: List[Dict[str, Any]]) -> str:
    """JSON string variant of the payload (useful for transport/logging)."""
    return json.dumps(build_context_payload(chunks), ensure_ascii=False)


