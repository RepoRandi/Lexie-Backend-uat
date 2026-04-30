"""
LlamaIndex RAG Implementation for Lexie
=====================================

This module provides a comprehensive RAG solution using LlamaIndex,
replacing or complementing the existing Google Cloud RAG implementation.

Key Features:
- Multiple vector stores (ChromaDB, Pinecone, Weaviate)
- Various embedding models (HuggingFace, OpenAI, Cohere)
- Advanced retrieval strategies (dense, sparse, hybrid)
- Document processing with intelligent chunking
- Caching and performance optimization
"""

import os
import json
import logging
import threading
from typing import List, Dict, Any, Optional, Union
from pathlib import Path
import uuid
import pickle
from datetime import datetime
import numpy as np
import re

# LlamaIndex Core
from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    StorageContext,
    load_index_from_storage,
    Settings,
    Document,
    ServiceContext,
    get_response_synthesizer
)
from llama_index.core.node_parser import SentenceSplitter, SemanticSplitterNodeParser
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.postprocessor import SimilarityPostprocessor
from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.storage.docstore import SimpleDocumentStore
from llama_index.core.storage.index_store import SimpleIndexStore

from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.llms.vertex import Vertex
import chromadb
from shared.config.env_config import GOOGLE_CLOUD_PROJECT, GOOGLE_CLOUD_LOCATION
from shared.config.model_config import SUPER_MODEL
from services.rag.llamaindex.vertexai_embedding_adapter import VertexAIEmbedding

logger = logging.getLogger(__name__)


class _ChromaLock:
    """RLock wrapper that logs when the lock is acquired and released."""
    def __init__(self):
        self._lock = threading.RLock()

    def __enter__(self):
        self._lock.acquire()
        logger.info("Chroma lock acquired")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        try:
            return False
        finally:
            self._lock.release()
            logger.info("Chroma lock released")


class LlamaIndexRAG:
    """
    Comprehensive RAG implementation using LlamaIndex
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize LlamaIndex RAG system
        
        Args:
            config: Configuration dictionary with settings for:
                - vector_store: "chroma", "pinecone", "weaviate"
                - embedding_model: "huggingface", "openai", "cohere"
                - llm: "vertex", "openai", "anthropic"
                - chunk_size: int
                - chunk_overlap: int
                - similarity_top_k: int
        """
        self.config = config
        self.vector_store = None
        self.embedding_model = None
        self.llm = None
        self.index = None
        self.query_engine = None
        self.storage_context = None
        self._doc_map_path = None
        self._doc_map = {}
        self._chroma_lock = _ChromaLock()  # Protects ChromaDB and doc_map; held only during insert/read (chunking & embedding outside lock)
        # BM25 reranker is stateless; no lazy model
        # Initialize components (Vertex + Chroma only)
        self._setup_embedding_model()
        self._setup_llm()
        self._setup_vector_store()
        self._setup_storage_context()
        
        # Load or create index
        self._load_or_create_index()
        # Initialize doc map for deletions/lookup
        try:
            persist_dir = self.config.get("persist_directory", "./.cache/llamaindex_index")
            self._doc_map_path = os.path.join(persist_dir, "doc_map.json")
            self._load_doc_map()
        except Exception:
            self._doc_map_path = None
        
    def _setup_embedding_model(self):
        """Setup embedding model based on config"""
        embedding_config = self.config.get("embedding", {})
        model_name = embedding_config.get("model_name", "gemini-embedding-001")
        output_dim = embedding_config.get("output_dimensionality")
        task_type = embedding_config.get("task_type")
        title = embedding_config.get("title")
        self.embedding_model = VertexAIEmbedding(
            model_name=model_name,
            output_dimensionality=output_dim,
            task_type=task_type,
            title=title,
        )
            
        # Set global embedding model
        Settings.embed_model = self.embedding_model
        logger.info(f"✅ Initialized embedding model: {model_name}")
        
    def _setup_llm(self):
        """Setup LLM based on config"""
        llm_config = self.config.get("llm", {})
        model_name = llm_config.get("model_name", SUPER_MODEL)
        self.llm = Vertex(
            model=model_name,
            project=GOOGLE_CLOUD_PROJECT,
            location=GOOGLE_CLOUD_LOCATION
        )
            
        # Set global LLM
        Settings.llm = self.llm
        logger.info(f"✅ Initialized LLM: {model_name}")
        
    def _setup_vector_store(self):
        """Setup vector store based on config"""
        vector_config = self.config.get("vector_store", {})
        chroma_client = chromadb.PersistentClient(
            path=vector_config.get("persist_directory", "./.cache/chroma_db")
        )
        chroma_collection = chroma_client.get_or_create_collection(
            name=vector_config.get("collection_name", "lexie_documents")
        )
        self.vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
        logger.info("✅ Initialized vector store: chroma")
        
    def _setup_storage_context(self):
        """Setup storage context for persistence"""
        self.storage_context = StorageContext.from_defaults(
            vector_store=self.vector_store,
            docstore=SimpleDocumentStore(),
            index_store=SimpleIndexStore()
        )
        
    def _load_or_create_index(self):
        """Load existing index or create new one"""
        persist_dir = self.config.get("persist_directory", "./.cache/llamaindex_index")
        
        try:
            # Try to load existing index
            if os.path.exists(persist_dir):
                self.index = load_index_from_storage(
                    storage_context=self.storage_context,
                    persist_dir=persist_dir
                )
                logger.info("✅ Loaded existing LlamaIndex from storage")
            else:
                # Create new index
                self.index = VectorStoreIndex.from_vector_store(
                    vector_store=self.vector_store,
                    storage_context=self.storage_context
                )
                logger.info("✅ Created new LlamaIndex")
                
        except Exception as e:
            logger.info(f"⚠️ Failed to load index, creating new one: {e}")
            self.index = VectorStoreIndex.from_vector_store(
                vector_store=self.vector_store,
                storage_context=self.storage_context
            )
            
        # Create query engine
        self._create_query_engine()
        
    def _create_query_engine(self):
        """Create query engine with retrieval strategy"""
        retrieval_config = self.config.get("retrieval", {})
        top_k = retrieval_config.get("top_k", 5)
        similarity_threshold = retrieval_config.get("similarity_threshold", 0.8)
        
        # Dense retrieval using vector similarity (only)
        retriever = VectorIndexRetriever(
            index=self.index,
            similarity_top_k=top_k
        )
            
        # Convert Chroma distance -> similarity then filter by similarity
        class _DistanceToSimilarity(BaseNodePostprocessor):
            def _postprocess_nodes(self, nodes, query_str=None):
                out = []
                for nws in nodes:
                    try:
                        if nws.score is not None:
                            sim = 1.0 - float(nws.score)
                            if sim < 0.0:
                                sim = 0.0
                            if sim > 1.0:
                                sim = 1.0
                            nws.score = sim
                    except Exception:
                        pass
                    out.append(nws)
                return out

        converter = _DistanceToSimilarity()
        postprocessor = SimilarityPostprocessor(similarity_cutoff=similarity_threshold)
        
        # Create query engine
        self.query_engine = RetrieverQueryEngine.from_args(
            retriever=retriever,
            node_postprocessors=[converter, postprocessor],
            response_mode="compact"
        )
        
        logger.info("✅ Created query engine with dense retrieval")

    # --------------------
    # Document ID mapping
    # --------------------
    def _load_doc_map(self) -> None:
        """Load doc_map from disk. Acquires _chroma_lock (updates _doc_map)."""
        with self._chroma_lock:
            if self._doc_map_path and os.path.exists(self._doc_map_path):
                try:
                    with open(self._doc_map_path, "r", encoding="utf-8") as f:
                        self._doc_map = json.load(f)
                except Exception:
                    self._doc_map = {}
            else:
                self._doc_map = {}

    def _save_doc_map(self) -> None:
        """Persist _doc_map to disk. Caller must hold _chroma_lock."""
        try:
            if self._doc_map_path:
                os.makedirs(os.path.dirname(self._doc_map_path), exist_ok=True)
                with open(self._doc_map_path, "w", encoding="utf-8") as f:
                    json.dump(self._doc_map, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    def resolve_file_ids_to_doc_ids(self, file_ids: List[str], reload_doc_map: bool = False) -> List[str]:
        """
        Resolve file_ids to doc_ids using the doc_map.

        Args:
            file_ids: List of file_ids (could also be doc_ids or filenames)
            reload_doc_map: Whether to reload doc_map from disk first

        Returns:
            List of doc_ids
        """
        if reload_doc_map:
            self._load_doc_map()
        with self._chroma_lock:
            doc_ids = []
            for file_id in file_ids:
                if not file_id:
                    continue
                key = f"file_id::{file_id}"
                doc_id = self._doc_map.get(key)
                if isinstance(doc_id, dict):
                    doc_id = doc_id.get("doc_id", file_id)
                if not doc_id:
                    key = f"filename::{file_id}"
                    doc_id = self._doc_map.get(key)
                if isinstance(doc_id, dict):
                    doc_id = doc_id.get("doc_id", file_id)
                if not doc_id:
                    doc_id = file_id
                doc_ids.append(doc_id if isinstance(doc_id, str) else str(doc_id))
                logger.debug(f"Resolved {file_id} -> {doc_ids[-1]}")
            return doc_ids

    def _compute_doc_id(self, metadata: dict) -> str:
        # Prefer explicit file_id if present
        file_id = metadata.get("file_id") or metadata.get("id")
        if file_id:
            return str(file_id)
        # Next prefer filename
        filename = metadata.get("filename") or metadata.get("file_name")
        if filename:
            return str(filename)
        # Fallback: random UUID
        return str(uuid.uuid4())

    def _compute_document_metrics(self, text: str, nodes: List) -> dict:
        
        total_chunks = len(nodes)
        
        # Adaptive sampling based on document size
        if total_chunks <= 20:
            # Small docs: analyze everything
            sample_nodes = nodes
            sample_text = text
        elif total_chunks <= 100:
            # Medium docs: sample 30%
            sample_size = max(20, int(total_chunks * 0.3))
            sample_indices = np.linspace(0, total_chunks - 1, sample_size, dtype=int)
            sample_nodes = [nodes[i] for i in sample_indices]
            sample_text = " ".join(node.text for node in sample_nodes)
        else:
            # Large docs (100+): sample fixed 40 chunks spread across document
            sample_size = 40
            sample_indices = np.linspace(0, total_chunks - 1, sample_size, dtype=int)
            sample_nodes = [nodes[i] for i in sample_indices]
            sample_text = " ".join(node.text for node in sample_nodes)
        
        # Now compute on sample (fast)
        words = sample_text.split()
        total_words = len(words)
        
        if total_words == 0:
            return {"total_chunks": total_chunks}
        
        # Lexical metrics (on sample)
        unique_words = len(set(w.lower() for w in words))
        unique_ratio = unique_words / total_words
        
        long_words = sum(1 for w in words if len(w) > 10)
        technical_density = long_words / total_words
        
        # Chunk-level metrics (cheap - just lengths)
        chunk_lengths = [len(node.text) for node in nodes]  # Still compute on all
        avg_chunk_len = np.mean(chunk_lengths)
        chunk_variance = np.std(chunk_lengths) / avg_chunk_len if avg_chunk_len > 0 else 0
        
        # Sentence structure (on sample)
        sentences = sample_text.count('.') + sample_text.count('!') + sample_text.count('?')
        avg_sentence_len = total_words / max(sentences, 1)
        
        return {
            "total_chunks": total_chunks,
            "avg_chunk_length": int(avg_chunk_len),
            "chunk_variance": round(chunk_variance, 3),
            "unique_token_ratio": round(unique_ratio, 3),
            "technical_density": round(technical_density, 3),
            "avg_sentence_length": round(avg_sentence_len, 2),
            "sampled": total_chunks > 20  # Track if metrics are sampled
        }

    @staticmethod
    def _chroma_safe_metadata(meta: Dict[str, Any]) -> Dict[str, Any]:
        """ChromaDB only accepts bool, int, float, str in metadata; no None. Return a safe copy.
        Replaces None with empty string so Chroma never receives None (avoids MetadataValue/Bool TypeError).
        Converts numpy scalars to Python types."""
        out: Dict[str, Any] = {}
        for k, v in meta.items():
            if v is None:
                out[k] = ""  # Chroma rejects None; use empty string to avoid schema/type errors
                continue
            # Normalize numpy scalars to Python types (Chroma can fail on np.bool_/np.int64 etc.)
            if isinstance(v, (np.integer, np.floating, np.bool_)):
                try:
                    v = v.item()
                except (ValueError, TypeError):
                    pass
            if isinstance(v, bool):
                out[k] = v
            elif isinstance(v, int):
                out[k] = int(v)
            elif isinstance(v, float):
                out[k] = float(v)
            elif isinstance(v, str):
                out[k] = v
            else:
                out[k] = str(v)
        return out

    def add_documents(self, documents: List[Document]) -> None:
        """
        Add documents to the index. Chunking and embedding run outside the lock;
        the lock is held only during ChromaDB insert and doc_map updates.
        """
        try:
            logger.info(f"[upload] add_documents: received {len(documents)} document(s)")
            last_doc_id = None
            last_md = {}

            for doc in documents:
                # --- Outside lock: chunking, metadata, embedding ---
                doc_id = getattr(doc, "doc_id", None)
                if not doc_id:
                    logger.debug("Document missing doc_id, computing from metadata")
                    doc_id = self._compute_doc_id(getattr(doc, "metadata", {}) or {})
                fn = (getattr(doc, "metadata", {}) or {}).get("filename", doc_id)
                logger.info(f"[upload] add_documents: processing doc_id={doc_id}, filename={fn}")

                chunk_size = self.config.get("chunk_size", 650)
                chunk_overlap = self.config.get("chunk_overlap", 70)
                from llama_index.core.node_parser import SentenceSplitter
                node_parser = SentenceSplitter(
                    chunk_size=chunk_size, 
                    chunk_overlap=chunk_overlap
                )
                nodes = node_parser.get_nodes_from_documents([doc])
                logger.info(f"[upload] Chunking done: {len(nodes)} chunks for {fn}")
                total_chunks = len(nodes)
                if total_chunks <= 9:
                    document_length_classification = 'short'
                elif total_chunks <= 35:
                    document_length_classification = 'medium'
                elif total_chunks <= 140:
                    document_length_classification = 'long'
                else:
                    document_length_classification = 'extra long'

                doc_metrics = self._compute_document_metrics(doc.text, nodes)
                doc_meta_chunk = f"{doc_id}_DOC_META"
                meta_embedding = [0.0] * self.embedding_model.output_dimensionality
                doc_level_metadata = {
                    "doc_id": doc_id,
                    "is_doc_meta": True,
                    "filename": doc.metadata.get("filename") if doc.metadata else None,
                    "file_type": doc.metadata.get("file_type") if doc.metadata else None,
                    "upload_timestamp": doc.metadata.get("upload_timestamp") if doc.metadata else None,
                    "source": doc.metadata.get("source") if doc.metadata else None,
                    "url": (doc.metadata.get("url") or doc.metadata.get("link")) if doc.metadata else None,
                    "total_chunks": total_chunks,
                    "doc_length_class": document_length_classification,
                    "avg_chunk_length": doc_metrics.get("avg_chunk_length"),
                    "chunk_variance": doc_metrics.get("chunk_variance"),
                    "unique_token_ratio": doc_metrics.get("unique_token_ratio"),
                    "technical_density": doc_metrics.get("technical_density"),
                    "avg_sentence_length": doc_metrics.get("avg_sentence_length"),
                    "sampled": doc_metrics.get("sampled", False)
                }

                chunk_ids = []
                chunk_texts = []
                chunk_metadatas = []
                for i, node in enumerate(nodes):
                    chunk_id = f"{doc_id}_chunk_{i}"
                    chunk_ids.append(chunk_id)
                    chunk_texts.append(node.text)
                    chunk_metadata = doc.metadata.copy() if doc.metadata else {}
                    chunk_metadata.update({
                        "doc_id": doc_id,
                        "chunk_index": i,
                        "is_doc_meta": False
                    })
                    chunk_metadatas.append(chunk_metadata)

                get_embeddings = getattr(
                    self.embedding_model, "get_text_embeddings", None
                )
                logger.info(f"[upload] Embedding {len(chunk_texts)} chunks for {fn}...")
                if callable(get_embeddings):
                    chunk_embeddings = get_embeddings(chunk_texts)
                else:
                    chunk_embeddings = [
                        self.embedding_model.get_text_embedding(t) for t in chunk_texts
                    ]
                logger.info(f"[upload] Embedding done for {fn}")

                md = getattr(doc, "metadata", {}) or {}
                last_doc_id = doc_id
                last_md = md

                # --- Lock only for ChromaDB insert and doc_map update ---
                # ChromaDB rejects None in metadata; only bool/int/float/str allowed
                doc_meta_safe = self._chroma_safe_metadata(doc_level_metadata)
                chunk_metadatas_safe = [self._chroma_safe_metadata(m) for m in chunk_metadatas]
                with self._chroma_lock:
                    collection = self.vector_store._collection
                    collection.add(
                        ids=[doc_meta_chunk],
                        embeddings=[meta_embedding],
                        documents=["DOCUMENT_METADATA"],
                        metadatas=[doc_meta_safe]
                    )
                    self._doc_map[f"doc_meta::{doc_id}"] = doc_level_metadata
                    logger.info(f"[upload] Inserting {len(chunk_ids)} chunks into ChromaDB for {fn}...")
                    collection.add(
                        ids=chunk_ids,
                        embeddings=chunk_embeddings,
                        documents=chunk_texts,
                        metadatas=chunk_metadatas_safe
                    )
                    logger.info(f"[upload] ChromaDB insert done: {len(chunk_ids)} chunks for {fn}")
                    if md.get("filename"):
                        self._doc_map[f"filename::{md['filename']}"] = doc_id
                    if md.get("file_id"):
                        self._doc_map[f"file_id::{md['file_id']}"] = doc_id

            with self._chroma_lock:
                self._save_doc_map()
                logger.info(f"[upload] Saved doc_map ({len(self._doc_map)} entries), persisting index")
                persist_dir = self.config.get("persist_directory", "./.cache/llamaindex_index")
                self.index.storage_context.persist(persist_dir=persist_dir)
            logger.info(f"[upload] add_documents finished: {len(documents)} document(s) added to index")
            return {
                "file_id": last_doc_id,
                "filename": last_md.get("filename"),
            }

        except Exception as e:
            logger.error(f"❌ Failed to add documents: {e}")
            raise
            
    def add_documents_from_files(self, file_paths: List[str]) -> None:
        """
        Add documents from file paths
        
        Args:
            file_paths: List of file paths to process
        """
        try:
            # Load documents
            documents = SimpleDirectoryReader(
                input_files=file_paths
            ).load_data()
            
            # Process documents with chunking
            chunk_size = self.config.get("chunk_size", 1024)
            chunk_overlap = self.config.get("chunk_overlap", 200)
            
            # Ensure doc_id based on filename before chunking
            for d in documents:
                md = getattr(d, "metadata", {}) or {}
                # Map typical keys: file_path, file_name
                if "filename" not in md:
                    if md.get("file_name"):
                        md["filename"] = md["file_name"]
                    elif md.get("file_path"):
                        try:
                            md["filename"] = os.path.basename(md["file_path"])
                        except Exception:
                            pass
                doc_id = self._compute_doc_id(md)
                try:
                    setattr(d, "doc_id", doc_id)
                except Exception:
                    pass
                # Update mapping
                if md.get("filename"):
                    self._doc_map[f"filename::{md['filename']}"] = doc_id

            # Create node parser
            node_parser = SentenceSplitter(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap
            )
            
            # Parse documents into nodes
            nodes = node_parser.get_nodes_from_documents(documents)
            
            # Add nodes to index
            self.index.insert_nodes(nodes)
            
            # Persist the index
            persist_dir = self.config.get("persist_directory", "./.cache/llamaindex_index")
            self.index.storage_context.persist(persist_dir=persist_dir)
            self._save_doc_map()
            
            logger.info(f"✅ Added {len(file_paths)} files to index")
            
        except Exception as e:
            logger.error(f"❌ Failed to add files: {e}")
            raise
            
    def query(self, query_text: str, **kwargs) -> Dict[str, Any]:
        """
        Query the RAG system
        
        Args:
            query_text: The query string
            **kwargs: Additional query parameters
            
        Returns:
            Dictionary containing response and metadata
        """
        try:
            # Execute query
            response = self.query_engine.query(query_text)
            
            # Extract relevant information
            result = {
                "response": str(response),
                "source_nodes": [],
                "metadata": {
                    "query": query_text,
                    "timestamp": datetime.now().isoformat(),
                    "model": self.config.get("llm", {}).get("model", "unknown")
                }
            }
            
            # Add source nodes if available
            if hasattr(response, 'source_nodes'):
                for node in response.source_nodes:
                    result["source_nodes"].append({
                        "text": node.text,
                        "score": getattr(node, 'score', None),
                        "metadata": node.metadata
                    })
                    
            logger.info(f"✅ Processed query: {query_text[:50]}...")
            return result
            
        except Exception as e:
            logger.error(f"❌ Query failed: {e}")
            raise

    def calculate_cosine_difference(self, a, b):
        a = np.array(a)
        b = np.array(b)
        sim = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
        dist = 1.0 - sim
        return dist

    def distance_to_similarity(self, dist):
        sim = 1.0 - float(dist)
        sim = max(0.0, min(1.0, sim))  # clamp between 0 and 1
        return sim
            
    def get_similar_documents(self, query_text: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Get similar documents without generating a response
        
        Args:
            query_text: The query string
            top_k: Number of similar documents to return
            
        Returns:
            List of similar documents with metadata
        """
        try:
            # Use retriever directly
            retriever = self.query_engine.retriever
            nodes = retriever.retrieve(query_text)
            # Convert distances to similarity for consistent scoring
            try:
                class _DistanceToSimilarity(BaseNodePostprocessor):
                    def _postprocess_nodes(self, nodes, query_str=None):
                        out = []
                        for nws in nodes:
                            try:
                                if nws.score is not None:
                                    sim = 1.0 - float(nws.score)
                                    if sim < 0.0:
                                        sim = 0.0
                                    if sim > 1.0:
                                        sim = 1.0
                                    nws.score = sim
                            except Exception:
                                pass
                            out.append(nws)
                        return out
                nodes = _DistanceToSimilarity()._postprocess_nodes(nodes)
            except Exception:
                pass
            
            # Format results
            results = []
            for i, node in enumerate(nodes[:top_k]):
                results.append({
                    "text": node.text,
                    "score": getattr(node, 'score', None),
                    "metadata": node.metadata,
                    "rank": i + 1
                })
                
            logger.info(f"✅ Retrieved {len(results)} similar documents")
            return results
            
        except Exception as e:
            logger.error(f"❌ Similarity search failed: {e}")
            raise 
            
    def _calculate_adaptive_k(self, doc_metadata: dict, base_length_class: str) -> dict:
        base_config = {
            'short': {
                'max_k': 999,
                'min_k': 1,
                'initial_threshold': 0.70
            },
            'medium': {
                'max_k': 12,
                'min_k': 6,
                'initial_threshold': 0.80
            },
            'long': {
                'max_k': 20,
                'min_k': 12,
                'initial_threshold': 0.78
            },
            'extra long': {
                'max_k': 35,
                'min_k': 20,
                'initial_threshold': 0.75
            }
        }

        config = base_config.get(base_length_class, base_config['medium']).copy()

        technical_density = doc_metadata.get("technical_density", 0.15)
        unique_ratio = doc_metadata.get("unique_token_ratio", 0.5)
        chunk_variance = doc_metadata.get("chunk_variance", 0.2)

        #now adjusting k based on the technical density of the document
        if technical_density > 0.25:
            config['max_k'] = int(config['max_k'] * 1.3)
            config['min_k'] = int(config['min_k'] * 1.2)
            config['initial_threshold'] -= 0.03 #when testing adjust this value also i'm not sure how much we are willing to compromise
            logger.debug(f"High technical desntiy ({technical_density: .3f}): " f"increased k range, lowered threshold")
        elif technical_density < 0.10:
            config['max_k'] = int(config['max_k'] * 0.9)
            config['initial_threshold'] += 0.02
            logger.debug(f"Low technical desntiy ({technical_density: .3f}): " f"decreased k range, increased threshold")

        
        #adjusting k based on chunk_variance eg. amount of boilerplate
        if chunk_variance > 0.3: #little/lesser boilerplate
            config['max_k'] = int(config['max_k'] * 1.2)
            config['initial_threshold'] -= 0.02
            logger.debug(f"High chunk variance ({chunk_variance:.3f}): " f"increased k, lowered threshold")

        
        #now adjusting k based on vocabulary range. More range suggests more complex/less repeititve???
        if unique_ratio < 0.3: #repetitive content
            config['max_k'] = int(config['max_k'] * 0.8)
            config['initial_threshold'] += 0.02
            logger.debug(f"Low unique ratio ({unique_ratio:.3f})" f"decreased km raised threshold")

        elif unique_ratio > 0.7:
            config['max_k'] = int(config['max_k'] * 1.1)
            logger.debug(f"High unique ratio ({unique_ratio:.3f}):  increased k")

        config['min_k'] = max(1, config['min_k'])
        config['max_k'] = max(config['min_k'], config['max_k'])

        config['initial_threshold'] = max(0.6, min(0.95, config['initial_threshold']))

        logger.debug(f"Final adative k config: {config}")

        return config
                
    def get_adaptive_threshold(self, query_text: str, base_threshold: float = 0.75) -> float:
        """
        Dynamically adjust similarity threshold based on query characteristics.
        Specific queries get lower thresholds to catch precise matches.
        
        Args:
            query_text: The search query
            base_threshold: Starting threshold value
            
        Returns:
            Adjusted threshold value
        """
        words = query_text.lower().split()
        
        if not words:
            return base_threshold
        
        # Indicators that query is looking for something specific
        specific_indicators = []
        
        # 1. Longer queries are often more specific
        specific_indicators.append(len(words) > 5)
        
        # 2. Contains proper nouns (capitalized words not at sentence start)
        proper_nouns = [word for word in query_text.split()[1:] if word and word[0].isupper()]
        specific_indicators.append(len(proper_nouns) > 0)
        
        # 3. Contains technical/long words
        specific_indicators.append(any(len(word) > 12 for word in words))
        
        # 4. Contains numbers, dates, or specific identifiers
        specific_indicators.append(any(char.isdigit() for char in query_text))
        
        # 5. Contains quotation marks (looking for exact phrases)
        specific_indicators.append('"' in query_text or "'" in query_text)
        
        # 6. Contains specific question words suggesting precise answer needed
        precise_question_words = ['when', 'where', 'who', 'which', 'specific', 'exactly']
        specific_indicators.append(any(word in words for word in precise_question_words))
        
        # Calculate specificity score (0 to 1)
        specificity_score = sum(specific_indicators) / len(specific_indicators)
        
        # Lower threshold for more specific queries
        # High specificity (0.8+) -> reduce threshold by 0.12
        # Medium specificity (0.5) -> reduce threshold by 0.075
        # Low specificity (0.2) -> reduce threshold by 0.03
        threshold_reduction = specificity_score * 0.15
        adjusted_threshold = base_threshold - threshold_reduction
        
        # Set floor to prevent retrieving too much noise
        final_threshold = max(adjusted_threshold, 0.60)
        
        logger.info(f"Query specificity: {specificity_score:.2f} | "
                    f"Threshold: {base_threshold:.2f} -> {final_threshold:.2f}")
        
        return final_threshold


    def split_into_sentences(self, text: str) -> List[str]:
        """
        Split text into sentences using simple regex.
        Handles common sentence boundaries.
        
        Args:
            text: Text to split
            
        Returns:
            List of sentences
        """
        # Split on sentence boundaries (. ! ?) followed by space and capital letter
        # Also handle common abbreviations
        sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z])', text)
        
        # Filter out very short "sentences" (likely not real sentences)
        sentences = [s.strip() for s in sentences if len(s.strip()) > 20]
        
        return sentences


    def extract_query_keywords(self, query_text: str) -> Dict[str, List]:
        """
        Extract important keywords from query for hybrid matching.
        Focuses on: numbers, proper nouns, rare words, quoted phrases, acronyms, and multi-word phrases.
        
        Args:
            query_text: The search query
            
        Returns:
            Dictionary with different types of keywords
        """
        keywords = {
            'numbers': [],
            'quoted_phrases': [],
            'rare_words': [],
            'important_terms': [],
            'acronyms': [],
            'multi_word_phrases': []
        }
        
        # Extract numbers (dollar amounts, years, percentages, etc.)
        # Fixed: More precise pattern that won't match lone punctuation
        numbers = re.findall(r'\$?\d+(?:[.,]\d+)*\s*(?:years?|days?|months?|dollars?|%)?', query_text)
        keywords['numbers'] = [n.strip() for n in numbers if n.strip() and any(c.isdigit() for c in n)]
        
        # Extract quoted phrases (exact matches wanted)
        quoted = re.findall(r'"([^"]+)"', query_text)
        keywords['quoted_phrases'] = quoted
        
        # Extract acronyms and terms in parentheses: (NFC), (ABC), etc.
        acronyms = re.findall(r'\(([A-Z]{2,})\)', query_text)
        keywords['acronyms'] = acronyms
        
        # Extract multi-word technical phrases (2-4 words)
        # Strategy: Look for noun-heavy phrases (words with length > 4)
        # This catches "need for closure", "cognitive dissonance" but not "what is the"
        multi_word_pattern = r'\b([a-z]{4,}\s+(?:for|of|in|to|and|or)\s+[a-z]{4,}(?:\s+[a-z]{4,})?)\b'
        multi_word = re.findall(multi_word_pattern, query_text.lower())
        
        # Also look for simple 2-word technical terms (both words > 5 chars)
        two_word_pattern = r'\b([a-z]{5,}\s+[a-z]{5,})\b'
        two_word = re.findall(two_word_pattern, query_text.lower())
        
        # Combine and filter out question/stop word patterns
        stop_patterns = {'according to', 'defined as in', 'what is', 'how does', 'where is', 'when was'}
        all_phrases = set(multi_word + two_word)
        multi_word_filtered = [p for p in all_phrases if p not in stop_patterns and len(p) > 8]
        keywords['multi_word_phrases'] = multi_word_filtered[:5]  # Limit to top 5
        
        # Extract potentially rare/technical words (length > 7, not common)
        common_words = {'specific', 'different', 'similar', 'according', 'abstract', 
                        'research', 'question', 'document', 'information'}
        words = query_text.lower().split()
        rare_words = [w.strip('.,?!') for w in words if len(w) > 7 and w.lower() not in common_words]
        keywords['rare_words'] = rare_words
        
        # Extract domain-specific terms (can be customized per use case)
        # Default: academic/research terms
        domain_terms = ['cognitive', 'closure', 'attribution', 'hypothesis', 'methodology',
                       'counterfeit', 'forgery', 'fraud', 'sentencing', 'disparity']
        found_terms = [term for term in domain_terms if term in query_text.lower()]
        keywords['important_terms'] = found_terms
        
        return keywords

    def keyword_boost_score(self, text: str, keywords: Dict[str, List], base_score: float) -> float:
        """
        Boost score if text contains important keywords from query.
        This catches "needle in haystack" cases with specific details.
        
        Args:
            text: Text to check
            keywords: Dictionary of extracted keywords
            base_score: Original similarity score
            
        Returns:
            Boosted score
        """
        text_lower = text.lower()
        boost = 0.0
        matches = []
        
        # Numbers are CRITICAL for specific examples
        for num in keywords['numbers']:
            num_clean = num.replace('$', '').replace(',', '').strip()
            if num_clean and (num_clean in text or num_clean in text_lower or num in text):
                boost += 0.15
                matches.append(f"number:{num}")
        
        # Quoted phrases indicate exact match needed
        for phrase in keywords['quoted_phrases']:
            if phrase.lower() in text_lower:
                boost += 0.20
                matches.append(f"phrase:{phrase}")
        
        # Acronyms are highly specific identifiers (e.g., "NFC")
        for acronym in keywords['acronyms']:
            # Check for both with and without parentheses
            if f"({acronym})" in text or f" {acronym} " in text or acronym in text:
                boost += 0.25  # Strongest boost - acronyms are very specific
                matches.append(f"acronym:{acronym}")
        
        # Multi-word phrases (e.g., "need for closure")
        for phrase in keywords['multi_word_phrases']:
            if phrase in text_lower:
                boost += 0.18  # Strong boost for multi-word technical terms
                matches.append(f"multi_phrase:{phrase}")
        
        # Rare/technical words with word boundaries
        for word in keywords['rare_words']:
            word_pattern = r'\b' + re.escape(word) + r'\b'
            if re.search(word_pattern, text_lower):
                boost += 0.10
                matches.append(f"rare:{word}")
        
        # Important domain terms (incremental boost per term)
        term_count = 0
        for term in keywords['important_terms']:
            term_pattern = r'\b' + re.escape(term) + r'\b'
            if re.search(term_pattern, text_lower):
                term_count += 1
        
        if term_count >= 1:
            boost += 0.08 * term_count
            matches.append(f"terms:{term_count}")
        
        # Cap total boost to prevent over-inflation
        boost = min(boost, 0.45)
        
        if boost > 0.05:
            logger.info(f"  🎯 Keyword boost: +{boost:.3f} | Matches: {matches}")
        
        boosted_score = min(base_score + boost, 1.0)
        return boosted_score

    def _tokenize_for_bm25(self, text: str) -> List[str]:
        """Simple tokenization for BM25: lowercase, split on non-alphanumeric."""
        return re.findall(r"\w+", text.lower()) if text else []

    def rerank_chunks_with_sentence_scores(
        self, 
        scored_chunks: List[Dict], 
        query_text: str,
        chunk_texts: List[str],
        chunk_weight: float = 0.6,
        keyword_weight: float = 0.4
    ) -> List[Dict]:
        """
        Rerank chunks using BM25 (lexical/sparse scoring).
        Falls back to keyword-based reranking if BM25 is unavailable.
        
        Args:
            scored_chunks: List of chunks with initial similarity scores
            query_text: Original query text
            chunk_texts: Actual text content for each chunk (same order as scored_chunks by index)
            chunk_weight: Weight for original similarity when blending (unused in pure BM25 mode)
            keyword_weight: Unused; kept for API compatibility
            
        Returns:
            Reranked list of chunks with boosted_score set from BM25 relevance.
        """
        if not scored_chunks or not chunk_texts:
            return scored_chunks

        # Passages in same order as scored_chunks
        passages = [chunk_texts[c["index"]] for c in scored_chunks]
        reranker_config = self.config.get("reranker", {})
        top_n = reranker_config.get("top_n")
        k1 = reranker_config.get("k1", 1.5)
        b = reranker_config.get("b", 0.75)

        logger.info("🔍 BM25 reranking...")
        try:
            from rank_bm25 import BM25Okapi
            tokenized_corpus = [self._tokenize_for_bm25(p) for p in passages]
            query_tokens = self._tokenize_for_bm25(query_text)
            if not query_tokens:
                logger.warning("Empty query tokens; using keyword fallback.")
                return self._rerank_chunks_keyword(
                    scored_chunks, query_text, chunk_texts, chunk_weight, keyword_weight
                )
            bm25 = BM25Okapi(tokenized_corpus, k1=k1, b=b)
            raw_scores = bm25.get_scores(query_tokens)
            scores = np.array(raw_scores, dtype=float)
            # Normalize to [0, 1] for consistency with rest of pipeline
            if len(scores) > 1 and scores.max() > scores.min():
                scores = (scores - scores.min()) / (scores.max() - scores.min())
            else:
                scores = np.clip(scores, 0.0, 1.0)
        except Exception as e:
            logger.warning(f"BM25 rerank failed: {e}. Using keyword fallback.")
            return self._rerank_chunks_keyword(
                scored_chunks, query_text, chunk_texts, chunk_weight, keyword_weight
            )

        for i, chunk in enumerate(scored_chunks):
            chunk["original_score"] = chunk["similarity"]
            chunk["boosted_score"] = float(scores[i]) if i < len(scores) else chunk["similarity"]
            chunk["reranked"] = True

        reranked_chunks = sorted(scored_chunks, key=lambda x: x["boosted_score"], reverse=True)
        if top_n is not None and top_n > 0:
            reranked_chunks = reranked_chunks[:top_n]

        logger.info(f"✅ Reranked {len(reranked_chunks)} chunks using BM25")
        return reranked_chunks

    def _rerank_chunks_keyword(
        self,
        scored_chunks: List[Dict],
        query_text: str,
        chunk_texts: List[str],
        chunk_weight: float,
        keyword_weight: float,
    ) -> List[Dict]:
        """Keyword-based reranking fallback (original implementation)."""
        logger.info("🔍 Keyword-based reranking fallback...")
        keywords = self.extract_query_keywords(query_text)
        reranked_chunks = []
        for chunk in scored_chunks:
            chunk_idx = chunk["index"]
            chunk_text = chunk_texts[chunk_idx]
            original_similarity = chunk["similarity"]
            keyword_boosted = self.keyword_boost_score(chunk_text, keywords, original_similarity)
            boost_amount = keyword_boosted - original_similarity
            boosted_score = np.clip(
                original_similarity + (boost_amount * keyword_weight), 0.0, 1.0
            )
            chunk["original_score"] = original_similarity
            chunk["boosted_score"] = float(boosted_score)
            chunk["reranked"] = True
            reranked_chunks.append(chunk)
        reranked_chunks.sort(key=lambda x: x["boosted_score"], reverse=True)
        return reranked_chunks

    
    def _get_document_relevance(self, query_embedding: np.ndarray, doc_id: str, collection) -> float:
        """
        Calculate document-level relevance by sampling chunks.
        Uses top-5 chunks to determine if document is worth processing fully.
        
        Args:
            query_embedding: Query embedding vector
            doc_id: Document ID to check
            collection: ChromaDB collection
            
        Returns:
            Average similarity score of top 5 chunks (0.0 to 1.0)
        """
        try:
            # Sample strategy: Get embeddings for first 10 chunks (fast check)
            # For very large docs, this is much faster than processing all chunks
            sample_results = collection.get(
                where={
                    "$and": [
                        {"doc_id": doc_id},
                        {"is_doc_meta": False}
                    ]
                },
                include=["embeddings"],
                limit=10  # Sample first 10 chunks
            )
            
            embeddings = sample_results.get("embeddings")
            if embeddings is None or len(embeddings) == 0:
                logger.warning(f"No embeddings found for doc {doc_id}")
                return 0.0
            
            # Ensure query_embedding is 1D array
            query_embedding = np.asarray(query_embedding).flatten()
            
            # Calculate similarities for sample
            embeddings_array = np.array(embeddings)
            
            # Ensure embeddings are 2D (num_chunks, embedding_dim)
            if embeddings_array.ndim == 1:
                embeddings_array = embeddings_array.reshape(1, -1)
            
            norms_query = np.linalg.norm(query_embedding)
            norms_docs = np.linalg.norm(embeddings_array, axis=1)
            
            # Ensure norms_docs is 1D
            norms_docs = np.asarray(norms_docs).flatten()
            
            # Compute dot products
            dot_products = np.dot(embeddings_array, query_embedding)
            
            # Ensure dot_products is 1D
            dot_products = np.asarray(dot_products).flatten()
            
            # Calculate similarities (element-wise division)
            similarities = dot_products / (norms_docs * norms_query + 1e-8)  # Add epsilon to avoid division by zero
            similarities = np.clip(similarities, 0.0, 1.0)
            
            # Take average of top 5 (or all if fewer than 5)
            top_k = min(5, len(similarities))
            top_scores = np.sort(similarities)[-top_k:]
            avg_relevance = float(np.mean(top_scores))
            
            logger.info(f"  🔍 Doc {doc_id} relevance score: {avg_relevance:.3f} "
                        f"(sampled {len(embeddings)} chunks, top-{top_k} avg)")
            
            return avg_relevance
            
        except Exception as e:
            logger.error(f"Failed to calculate document relevance for {doc_id}: {e}", exc_info=True)
            return 0.5  # Return neutral score on error
            
                
    def get_top_k_chunks(self, query_text: str, document_ids: List[str], base_min_dist: float = 0.75) -> dict:
        try:
            if not document_ids:
                return {}
            # Generate query embedding once (outside lock; no Chroma access)
            query_embedding = np.array(self.embedding_model.get_text_embedding(query_text))
            min_dist = self.get_adaptive_threshold(query_text, base_threshold=base_min_dist)
            relevant_embeddings = {}

            with self._chroma_lock:
                collection = self.vector_store._collection
                for doc_id in document_ids:
                    doc_relevance = self._get_document_relevance(query_embedding, doc_id, collection)
                    logger.info(f"for doc_id {doc_id}, the relevance is {doc_relevance}")

                    metadata_chunks = f"{doc_id}_DOC_META"
                    logger.info(f"the id of the chunks i am looking for!: {metadata_chunks}")
                    meta_results = collection.get(
                        ids=[metadata_chunks],
                        include=["metadatas"]
                    )

                    if not meta_results or not meta_results.get("metadatas") or len(meta_results["metadatas"]) == 0:
                        logger.warning(f"No metadata chunk found for doc_id: {doc_id}")
                        document_name = doc_id
                        doc_metadata = {
                            "doc_id": doc_id,
                            "doc_length_class": "medium",
                            "total_chunks": None
                        }
                        doc_length_class = "medium"
                    else:
                        doc_metadata = meta_results["metadatas"][0]
                        document_name = doc_metadata.get("filename") or doc_id
                        doc_length_class = doc_metadata.get("doc_length_class", "medium")

                    config = self._calculate_adaptive_k(doc_metadata, doc_length_class)

                    if doc_relevance < 0.70:
                        config['max_k'] = int(config['max_k'] * 0.5)
                        config['min_k'] = max(1, int(config['min_k'] * 0.5))
                        config['initial_threshold'] += 0.10
                        logger.info(f"📉 Low relevance ({doc_relevance:.3f}) for doc {doc_id}: "
                                    f"Reduced k to {config['min_k']}-{config['max_k']}, "
                                    f"raised threshold to {config['initial_threshold']:.2f}")
                    elif doc_relevance < 0.75:
                        config['max_k'] = int(config['max_k'] * 0.7)
                        config['min_k'] = max(1, int(config['min_k'] * 0.8))
                        config['initial_threshold'] += 0.05
                        logger.info(f"📊 Medium-low relevance ({doc_relevance:.3f}) for doc {doc_id}: "
                                    f"Reduced k to {config['min_k']}-{config['max_k']}, "
                                    f"raised threshold to {config['initial_threshold']:.2f}")
                    else:
                        logger.info(f"✅ High relevance ({doc_relevance:.3f}) for doc {doc_id}: "
                                    f"Using normal k range {config['min_k']}-{config['max_k']}")

                    logger.info(f"Doc {doc_id} ({doc_length_class}): "
                                f"k range [{config['min_k']} -- {config['max_k']}], "
                                f"threshold {config['initial_threshold']:.2f}")

                    results = collection.get(
                        where={
                            "$and": [
                                {"doc_id": doc_id},
                                {"is_doc_meta": False}
                            ]
                        },
                        include=["metadatas", "embeddings", "documents"]
                    )

                    if results is None:
                        logger.warning(f"No results returned for doc_id: {doc_id}")
                        continue

                    embeddings = results.get("embeddings")
                    if embeddings is None or len(embeddings) == 0:
                        logger.info(f"No chunks found for doc_id: {doc_id}")
                        continue
                    num_chunks = len(embeddings)
                    logger.info(f"Processing doc_id {doc_id}: {num_chunks} chunks")

                    embeddings_array = np.array(embeddings)
                    norms_query = np.linalg.norm(query_embedding)
                    norms_docs = np.linalg.norm(embeddings_array, axis=1)
                    dot_products = np.dot(embeddings_array, query_embedding)
                    similarities = dot_products / (norms_docs * norms_query)
                    similarities = np.clip(similarities, 0.0, 1.0)

                    scored_chunks = [
                        {
                            "similarity": float(sim),
                            "embedding": emb,
                            "text": results['documents'][i],
                            "index": i
                        }
                        for i, (sim, emb) in enumerate(zip(similarities, embeddings_array))
                    ]
                    scored_chunks.sort(key=lambda x: x["similarity"], reverse=True)
                    chunk_texts = results.get('documents', [])

                    if chunk_texts and len(chunk_texts) > 0 and len(chunk_texts) == len(scored_chunks):
                        logger.info(f"  🔄 Applying sentence-level + keyword reranking for doc {doc_id}")
                        scored_chunks = self.rerank_chunks_with_sentence_scores(
                            scored_chunks=scored_chunks,
                            query_text=query_text,
                            chunk_texts=chunk_texts,
                            chunk_weight=0.5,
                            keyword_weight=0.2
                        )
                        for chunk in scored_chunks:
                            chunk['similarity'] = chunk.get('boosted_score', chunk['similarity'])

                    if doc_length_class == 'short':
                        final_k = num_chunks
                        final_threshold = 0.0
                        logger.info(f"Short document: returning all {final_k} chunks")
                    else:
                        k_config = {
                            'medium': {'max_k': 15, 'min_k': 8, 'initial_threshold': min_dist},
                            'long': {'max_k': 25, 'min_k': 15, 'initial_threshold': min_dist},
                            'extra long': {'max_k': 50, 'min_k': 25, 'initial_threshold': min_dist}
                        }
                        config = k_config.get(doc_length_class, k_config['medium'])
                        threshold = config['initial_threshold']
                        relevant_count = sum(1 for c in scored_chunks if c["similarity"] >= threshold)
                        logger.info(f"Initial threshold {threshold:.2f}: {relevant_count} chunks qualify")
                        while relevant_count < config['min_k'] and threshold > 0.55:
                            threshold -= 0.01
                            relevant_count = sum(1 for c in scored_chunks if c["similarity"] >= threshold)
                        final_k = min(relevant_count, config['max_k'])
                        final_threshold = threshold
                        logger.info(f"Doc {doc_id}: threshold={threshold:.2f}, "
                                    f"relevant={relevant_count}, final_k={final_k}")

                    top_chunks = scored_chunks[:final_k]
                    embeddings_only = [chunk['embedding'].tolist() for chunk in top_chunks]
                    top_chunk_texts = [chunk_texts[chunk['index']] for chunk in top_chunks] if chunk_texts else []
                    for i, chunk in enumerate(scored_chunks[:10]):
                        if chunk_texts and chunk['index'] < len(chunk_texts):
                            chunk_text = chunk_texts[chunk['index']]
                            logger.info(f"Rank {i+1}: Score={chunk['similarity']:.3f} | Preview: {chunk_text[:100]}...")

                    link = doc_metadata.get("url") or doc_metadata.get("link")
                    relevant_embeddings[doc_id] = {
                        "embeddings": embeddings_only,
                        "texts": top_chunk_texts,
                        "filename": document_name,
                        "url": link,
                        "metadata": {
                            "total_chunks": num_chunks,
                            "selected_chunks": final_k,
                            "doc_length_class": doc_length_class,
                            "min_similarity": float(top_chunks[-1]["similarity"]) if top_chunks else 0.0,
                            "max_similarity": float(top_chunks[0]["similarity"]) if top_chunks else 0.0,
                            "adjusted_threshold": min_dist,
                            "query_specificity": "high" if min_dist < 0.70 else "medium" if min_dist < 0.75 else "low",
                            "reranked": bool(chunk_texts and len(chunk_texts) == len(scored_chunks)),
                            "final_threshold": round(final_threshold, 3),
                            "avg_similarity": round(float(np.mean([c["similarity"] for c in top_chunks])), 3) if top_chunks else 0.0,
                            "technical_density": doc_metadata.get("technical_density"),
                            "unique_token_ratio": doc_metadata.get("unique_token_ratio"),
                            "chunk_variance": doc_metadata.get("chunk_variance")
                        }
                    }

                logger.info(f"✅ Retrieved top-k chunks for {len(relevant_embeddings)} documents")
                all_texts = []
                total_chunk_num = 0
                for doc_id, data in relevant_embeddings.items():
                    chunks_returned = len(data["texts"])
                    all_texts.extend(data["texts"])
                    total_chunk_num += data["metadata"]["total_chunks"]
                    logger.info(f"📊 Doc {doc_id}: Returned {chunks_returned}/{data['metadata']['total_chunks']} chunks "
                                f"(similarity range: {data['metadata']['min_similarity']:.3f}-{data['metadata']['max_similarity']:.3f})")

                result = {
                    "texts": all_texts,
                    "totalChunkNum": total_chunk_num,
                    "per_document_metadata": relevant_embeddings
                }
                logger.info(f"✅ Retrieved {len(all_texts)} chunks from {len(relevant_embeddings)} documents")
                return result

        except Exception as e:
            logger.error(f"Failed to get top-k-chunks: {e}", exc_info=True)
            return {}
        
        
    

    def get_document_by_doc_id(self, document_ids: List[str]) -> List[Dict[str, Any]]:
        """
        Retrieves document chunks from the vector store based on a list of document IDs.

        Args:
            document_ids: A list of document IDs to retrieve.

        Returns:
            List of documents in format: [{"document_name": str, "chunks": [str, str, ...]}]
        """
        try:
            if not document_ids:
                return []
            with self._chroma_lock:
                collection = self.vector_store._collection
                result_documents = []
                for doc_id in document_ids:
                    metadata_chunk_id = f"{doc_id}_DOC_META"
                    meta_results = collection.get(
                        ids=[metadata_chunk_id],
                        include=["metadatas"]
                    )
                    document_name = "Unknown Document"
                    link = None
                    if meta_results and meta_results.get("metadatas"):
                        meta = meta_results["metadatas"][0]
                        document_name = meta.get("filename", doc_id)
                        link = meta.get("url") or meta.get("link")

                    results = collection.get(
                        where={
                            "$and": [
                                {"doc_id": doc_id},
                                {"is_doc_meta": False}
                            ]
                        },
                        include=["metadatas", "documents"]
                    )
                    if not results or not results.get('metadatas'):
                        logger.warning(f"No chunks found for doc_id: {doc_id}")
                        result_documents.append({
                            "document_name": document_name,
                            "chunks": [],
                            **({"link": link} if link else {})
                        })
                        continue

                    chunk_data = []
                    metadatas = results.get('metadatas', [])
                    documents = results.get('documents', [])
                    for i, metadata in enumerate(metadatas):
                        try:
                            chunk_no = metadata.get("chunk_index")
                            if chunk_no is not None:
                                content = documents[i] if i < len(documents) else ""
                                chunk_data.append((chunk_no, content))
                        except (IndexError, ValueError) as e:
                            logger.error(f"Error processing chunk {i} for doc_id {doc_id}: {e}")
                    chunk_data.sort(key=lambda x: x[0])
                    sorted_chunks = [content for _, content in chunk_data]
                    logger.info(f"Retrieved {len(sorted_chunks)} chunks for {document_name}")
                    entry = {"document_name": document_name, "chunks": sorted_chunks}
                    if link:
                        entry["link"] = link
                    result_documents.append(entry)
                return result_documents

        except Exception as e:
            logger.error(f"Failed to get chunks for file_ids {document_ids}: {e}", exc_info=True)
            return []
    
    def delete_documents(self, document_ids: List[str]) -> None:
        """
        Delete documents from the index, including metadata chunks

        Args:
            document_ids: List of document IDs to delete
        """
        try:
            if not document_ids:
                logger.warning("No document IDs provided for deletion")
                return
            with self._chroma_lock:
                collection = self.vector_store._collection
                deleted_count = 0
                for doc_id in document_ids:
                    if not doc_id:
                        continue
                    logger.info(f"Attempting to delete doc_id: {doc_id}")
                    try:
                        results = collection.get(
                            where={"doc_id": doc_id},
                            include=["metadatas"]
                        )
                        chunk_ids_to_delete = results.get('ids', [])
                        if not chunk_ids_to_delete:
                            all_results = collection.get(include=["metadatas"])
                            chunk_ids_to_delete = [
                                id for id, meta in zip(all_results.get('ids', []), all_results.get('metadatas', []))
                                if meta.get('doc_id') == doc_id or id.startswith(f"{doc_id}_")
                            ]
                        if chunk_ids_to_delete:
                            logger.info(f"Found {len(chunk_ids_to_delete)} chunks to delete for {doc_id}")
                            collection.delete(ids=chunk_ids_to_delete)
                            deleted_count += 1
                            logger.info(f"✅ Deleted {len(chunk_ids_to_delete)} chunks for doc_id: {doc_id}")
                        else:
                            logger.warning(f"No chunks found for doc_id: {doc_id}")
                    except Exception as e:
                        logger.error(f"Failed to delete chunks from ChromaDB for {doc_id}: {e}", exc_info=True)
                        continue

                    try:
                        if hasattr(self.index, 'docstore') and self.index.docstore:
                            if doc_id in self.index.docstore.docs:
                                self.index.docstore.delete_document(doc_id)
                                logger.debug(f"Deleted {doc_id} from docstore")
                    except Exception as e:
                        logger.debug(f"Could not delete from docstore (may not exist): {e}")
                    try:
                        self.index.delete_ref_doc(doc_id, delete_from_docstore=True)
                        logger.debug(f"Deleted ref_doc for {doc_id}")
                    except Exception as e:
                        logger.debug(f"Could not delete ref_doc (may not exist): {e}")

                    keys_to_remove = []
                    for key, value in list(self._doc_map.items()):
                        if value == doc_id or key.endswith(f"::{doc_id}"):
                            keys_to_remove.append(key)
                    for key in keys_to_remove:
                        self._doc_map.pop(key, None)
                        logger.debug(f"Removed doc_map entry: {key}")
                    logger.info(f"Cleaned up {len(keys_to_remove)} doc_map entries for {doc_id}")

                persist_dir = self.config.get("persist_directory", "./.cache/llamaindex_index")
                self._save_doc_map()
                logger.info("Saved updated doc_map")
                try:
                    self.index.storage_context.persist(persist_dir=persist_dir)
                    logger.debug("Persisted storage context")
                except Exception as e:
                    logger.debug(f"Could not persist storage context: {e}")
                logger.info(f"✅ Successfully deleted {deleted_count}/{len(document_ids)} documents from index")
                if deleted_count > 0:
                    self._verify_deletion(document_ids)

        except Exception as e:
            logger.error(f"❌ Failed to delete documents: {e}", exc_info=True)
            raise


    def _verify_deletion(self, document_ids: List[str]) -> None:
        """Verify that documents were actually deleted (caller must hold _chroma_lock if needed)."""
        try:
            collection = self.vector_store._collection
            for doc_id in document_ids:
                results = collection.get(
                    where={"doc_id": doc_id},
                    include=[]
                )
                remaining = len(results.get('ids', []))
                if remaining > 0:
                    logger.warning(f"⚠️ {remaining} chunks still exist for doc_id {doc_id}")
                else:
                    logger.debug(f"✅ Verified deletion of {doc_id}")
        except Exception as e:
            logger.debug(f"Could not verify deletion: {e}")


    def delete_by_filename(self, filename: str) -> bool:
        """
        Delete a document by filename

        Args:
            filename: Filename to delete

        Returns:
            True if deleted successfully, False if not found
        """
        try:
            with self._chroma_lock:
                key = f"filename::{filename}"
                doc_id = self._doc_map.get(key)
            if not doc_id:
                logger.info(f"No document found with filename: {filename}")
                return False
            self.delete_documents([doc_id])
            logger.info(f"✅ Deleted document with filename: {filename}")
            return True
            
        except Exception as e:
            logger.error(f"❌ Failed to delete by filename {filename}: {e}")
            return False
            
    def get_index_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the index
        
        Returns:
            Dictionary containing index statistics
        """
        try:
            with self._chroma_lock:
                stats = {
                    "total_documents": len(self.storage_context.docstore.docs),
                    "vector_store_type": self.config.get("vector_store", {}).get("type", "unknown"),
                    "embedding_model": self.config.get("embedding", {}).get("model", "unknown"),
                    "llm": self.config.get("llm", {}).get("model", "unknown"),
                    "chunk_size": self.config.get("chunk_size", 1024),
                    "chunk_overlap": self.config.get("chunk_overlap", 200)
                }
            return stats
            
        except Exception as e:
            logger.error(f"❌ Failed to get index stats: {e}")
            return {"error": str(e)}


DEFAULT_CONFIG = {
    "vector_store": {
        "persist_directory": "./.cache/chroma_db",
        "collection_name": "lexie_documents"
    },
    "embedding": {
        "model_name": "gemini-embedding-001",
        "output_dimensionality": 3072
    },
    "llm": {
        "model_name": SUPER_MODEL
    },
    "retrieval": {
        "top_k": 5,
        "similarity_threshold": 0.8
    },
    "chunk_size": 650,
    "chunk_overlap": 70,
    "persist_directory": "./.cache/llamaindex_index",
    "reranker": {
        "type": "bm25",
        "top_n": None,  # None = return all in reranked order
        "k1": 1.5,      # BM25 term frequency saturation
        "b": 0.75       # BM25 length normalization
    }
}


