"""
RAG service models
"""
from pydantic import BaseModel


class GetTopKRequest(BaseModel):
    rag_query: str
    top_k: int = 5

