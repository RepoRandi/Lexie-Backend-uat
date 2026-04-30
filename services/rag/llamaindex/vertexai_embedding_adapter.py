from typing import List, Optional, Any
import logging

from google import genai
from google.genai.types import EmbedContentConfig

try:
    # Preferred import for llama-index-core
    from llama_index.core.embeddings import BaseEmbedding
except Exception:
    try:
        from llama_index.core.embeddings.base import BaseEmbedding  # older layout
    except Exception:
        from llama_index.embeddings.base import BaseEmbedding  # type: ignore

try:
    from pydantic import PrivateAttr
except Exception:
    from pydantic.v1 import PrivateAttr  # type: ignore


class VertexAIEmbedding(BaseEmbedding):
    """
    LlamaIndex-compatible embedding model backed by google.genai Vertex AI embeddings.

    Uses `gemini-embedding-001` (Vertex AI) by default. No API key needed when
    running with Google ADC or appropriate environment on GCP/Vertex.
    """

    # Public config fields (pydantic-managed)
    model_name: str = "gemini-embedding-001"
    task_type: Optional[str] = None
    output_dimensionality: Optional[int] = None
    title: Optional[str] = None
    max_texts_per_request: int = 250

    # Private attributes
    _client: Any = PrivateAttr(default=None)
    _logger: Any = PrivateAttr(default=None)

    def __init__(self, **data: Any) -> None:
        super().__init__(**data)
        object.__setattr__(self, "_client", genai.Client())
        object.__setattr__(self, "_logger", logging.getLogger(__name__))

    def _embed(self, texts: List[str]) -> List[List[float]]:
        """
        Calls Vertex AI embeddings with batching and limit-aware logging.

        Limits (per Google docs):
        - Max 250 input texts per request
        - Max ~20,000 input tokens per request (400 on overflow)
        - Max 2,048 tokens per individual text (excess may be truncated)
        """
        if not texts:
            return []

        approx_chars_per_token = 4
        per_text_char_warn = 2048 * approx_chars_per_token
        total_token_limit = 20000

        for idx, t in enumerate(texts):
            if isinstance(t, str) and len(t) > per_text_char_warn:
                self._logger.warning(
                    "Embedding input %d length ~%d chars may exceed ~2048 tokens; API could truncate.",
                    idx, len(t)
                )

        batched_vectors: List[List[float]] = []
        total_len_chars = sum(len(t) for t in texts if isinstance(t, str))
        approx_total_tokens = total_len_chars // approx_chars_per_token
        if approx_total_tokens > total_token_limit:
            self._logger.warning(
                "Approx total tokens ~%d may exceed 20,000 token limit; splitting into multiple requests.",
                approx_total_tokens
            )

        for start in range(0, len(texts), self.max_texts_per_request):
            batch = texts[start:start + self.max_texts_per_request]
            try:
                cfg = EmbedContentConfig(
                    task_type=self.task_type,
                    output_dimensionality=self.output_dimensionality,
                    title=self.title,
                )
                response = self._client.models.embed_content(
                    model=self.model_name,
                    contents=batch,
                    config=cfg,
                )

                if hasattr(response, "embeddings") and response.embeddings:
                    for emb in response.embeddings:
                        batched_vectors.append(list(emb.values))
                elif isinstance(response, list):
                    for item in response:
                        if hasattr(item, "embeddings") and item.embeddings:
                            batched_vectors.append(list(item.embeddings[0].values))
                else:
                    try:
                        for item in response:
                            batched_vectors.append(list(item.values))
                    except Exception:
                        raise RuntimeError("Unexpected embedding response format from google.genai")

            except Exception as e:
                self._logger.error(
                    "Embedding request failed (batch size=%d). Likely exceeded per-request limits or invalid input. Error: %s",
                    len(batch), str(e)
                )
                raise

        return batched_vectors

    # LlamaIndex BaseEmbedding required methods
    def _get_text_embedding(self, text: str) -> List[float]:
        return self._embed([text])[0]

    def _get_query_embedding(self, query: str) -> List[float]:
        return self._embed([query])[0]

    async def _aget_query_embedding(self, query: str) -> List[float]:
        # Simple sync wrapper; can be optimized with an async client if available
        return self._get_query_embedding(query)

    # LlamaIndex interface methods
    def get_text_embedding(self, text: str) -> List[float]:
        return self._embed([text])[0]

    def get_query_embedding(self, query: str) -> List[float]:
        return self._embed([query])[0]

    def get_text_embeddings(self, texts: List[str]) -> List[List[float]]:
        return self._embed(texts)


