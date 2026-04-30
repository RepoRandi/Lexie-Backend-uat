import os
import sys
import asyncio
from pathlib import Path

from .llamaindex_rag import LlamaIndexRAG, DEFAULT_CONFIG
from llama_index.core import Document
from .prompt_builder import build_context_prompt, build_context_payload_json, build_context_messages


def _safe_print(text: str) -> None:
    try:
        print(text)
    except UnicodeEncodeError:
        # Fallback for Windows consoles that can't render certain Unicode
        sys.stdout.write(text.encode("cp1252", errors="replace").decode("cp1252", errors="ignore") + "\n")


def main():
    # Ensure Google ADC is configured prior to running this test.
    # Example: gcloud auth application-default login

    # Use a persona-specific directory if desired
    persist_root = Path("./.cache")
    chroma_dir = persist_root / "chroma_db" / "test_persona"
    index_dir = persist_root / "llamaindex_index" / "test_persona"
    chroma_dir.mkdir(parents=True, exist_ok=True)
    index_dir.mkdir(parents=True, exist_ok=True)

    config = DEFAULT_CONFIG.copy()
    config["vector_store"]["persist_directory"] = str(chroma_dir)
    config["vector_store"]["collection_name"] = "lexie_documents_test_persona"
    config["persist_directory"] = str(index_dir)

    rag = LlamaIndexRAG(config)

    # Create or load sample doc
    sample_path = Path(__file__).parent / "sample_doc.txt"
    if not sample_path.exists():
        sample_path.write_text(
            "This is a document to analyse. What are the main settings?",
            encoding="utf-8",
        )

    # Add doc
    doc = Document(
        text=sample_path.read_text(encoding="utf-8"),
        metadata={"filename": str(sample_path.name), "source": "unit_test"},
    )
    rag.add_documents([doc])

    # Query (aligned to sample_doc content for high-precision retrieval)
    query = "What is the Golden Rule for document analysis?"
    result = rag.query(query)
    _safe_print("Response:\n" + str(result.get("response")))
    _safe_print("Sources (used in response):")
    for s in result.get("source_nodes", []):
        _safe_print("--- SOURCE START ---")
        _safe_print((s.get("text") or "").strip())
        _safe_print("--- SOURCE END ---\n")

    # Also show all retrieved chunks (top_k), not just those used in answer
    _safe_print("Retrieved chunks (top_k):")
    retrieved = rag.get_similar_documents(query_text=query, top_k=config.get("retrieval", {}).get("top_k", 5))
    for r in retrieved:
        _safe_print(f"--- CHUNK RANK: {r.get('rank')} SCORE: {r.get('score')} ---")
        _safe_print((r.get("text") or "").strip())
        _safe_print("--- CHUNK END ---\n")

    # Build compiled context prompt
    compiled = build_context_prompt(retrieved)
    _safe_print("\nCompiled Context Prompt:\n")
    _safe_print(compiled)

    # Also show JSON payload and chat messages preview
    _safe_print("\nCompiled Context Payload (JSON):\n")
    _safe_print(build_context_payload_json(retrieved))
    _safe_print("\nChat Messages Preview:\n")
    msgs = build_context_messages(retrieved, user_prompt=query)
    for m in msgs:
        _safe_print(f"[{m['role']}]\n{m['content'][:400]}\n")


if __name__ == "__main__":
    main()


