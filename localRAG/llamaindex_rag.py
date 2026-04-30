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
from typing import List, Dict, Any, Optional, Union, Tuple
from pathlib import Path
import uuid
import pickle
from datetime import datetime
import numpy as np
import re
import time
from typing import List
from llama_index.core import Document
import asyncio
from concurrent.futures import ThreadPoolExecutor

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
from env_config import GOOGLE_CLOUD_PROJECT, GOOGLE_CLOUD_LOCATION
from localRAG.vertexai_embedding_adapter import VertexAIEmbedding

logger = logging.getLogger(__name__)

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
        model_name = llm_config.get("model_name", "gemini-2.5-pro")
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
        if self._doc_map_path and os.path.exists(self._doc_map_path):
            try:
                with open(self._doc_map_path, "r", encoding="utf-8") as f:
                    self._doc_map = json.load(f)
            except Exception:
                self._doc_map = {}
        else:
            self._doc_map = {}

    def _save_doc_map(self) -> None:
        try:
            if self._doc_map_path:
                os.makedirs(os.path.dirname(self._doc_map_path), exist_ok=True)
                with open(self._doc_map_path, "w", encoding="utf-8") as f:
                    json.dump(self._doc_map, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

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
        

    async def add_documents(self, documents: List[Document]) -> dict:
        """
        Add documents to the index with hybrid embedding (ASYNC VERSION)
        
        Args:
            documents: List of LlamaIndex Document objects
            
        Returns:
            dict: Upload result with file_id and filename
        """
        max_retries = 3
        retry_delay = 1.0
        docs_processed_successfully = []

        for attempt in range(max_retries):
            try:
                collection = self.vector_store._collection
                
                for doc in documents:
                    # Setup and ID Generation
                    doc_id = getattr(doc, "doc_id", None)
                    if not doc_id:
                        doc_id = self._compute_doc_id(getattr(doc, "metadata", {}) or {})

                    # Chunking
                    chunk_size = self.config.get("chunk_size", 650)
                    chunk_overlap = self.config.get("chunk_overlap", 70)
                    
                    from llama_index.core.node_parser import SentenceSplitter
                    node_parser = SentenceSplitter(
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap
                    )

                    nodes = node_parser.get_nodes_from_documents([doc])
                    logger.info(f"Split document {doc_id} into {len(nodes)} chunks")
                    total_chunks = len(nodes)
                    chunk_texts = [node.text for node in nodes]
                    
                    processor = OptimizedAsyncEmbeddingProcessor(
                        embedding_model=self.embedding_model,
                        max_concurrent=20,  # Adjust based on your API limits
                        retry_attempts=3,
                        retry_delay=0.5
                    )

                    logger.info(f"🚀 Generating embeddings for {len(chunk_texts)} chunks...")
                    start_time = time.time()
                    
                    # Run synchronous function in thread pool to not block async loop
                    chunk_embeddings = await processor.generate_embeddings_batch(
                        chunk_texts,
                        True  # show_progress
                    )
                    
                    # Debug: Check if embeddings were generated
                    if chunk_embeddings is None:
                        logger.error("❌ Embeddings generation returned None!")
                        raise ValueError("Embedding generation failed - returned None")
                    
                    if len(chunk_embeddings) == 0:
                        logger.error("❌ No embeddings were generated!")
                        raise ValueError("Embedding generation failed - empty list")
                    
                    if len(chunk_embeddings) != len(chunk_texts):
                        logger.error(f"❌ Mismatch: {len(chunk_texts)} texts but {len(chunk_embeddings)} embeddings")
                        raise ValueError(f"Embedding count mismatch: expected {len(chunk_texts)}, got {len(chunk_embeddings)}")
                    
                    elapsed = time.time() - start_time
                    logger.info(
                        f"✅ Generated {len(chunk_embeddings)} embeddings in {elapsed:.2f}s "
                        f"({len(chunk_embeddings)/elapsed:.1f} embeddings/sec)"
                    )
                    
                    # Document classification
                    if total_chunks <= 9: 
                        document_length_classification = 'short'
                    elif total_chunks <= 35:
                        document_length_classification = 'medium'
                    elif total_chunks <= 140:
                        document_length_classification = 'long'
                    else:
                        document_length_classification = 'extra long'

                    doc_metrics = self._compute_document_metrics(doc.text, nodes)

                    doc_level_metadata = {
                        "doc_id": doc_id,
                        "is_doc_meta": True,
                        "filename": doc.metadata.get("filename"),
                        "file_type": doc.metadata.get("file_type"),
                        "upload_timestamp": doc.metadata.get("upload_timestamp"),
                        "source": doc.metadata.get("source"),
                        "total_chunks": total_chunks,
                        "doc_length_class": document_length_classification,
                        "avg_chunk_length": doc_metrics.get("avg_chunk_length"),
                        "chunk_variance": doc_metrics.get("chunk_variance"),
                        "unique_token_ratio": doc_metrics.get("unique_token_ratio"),
                        "technical_density": doc_metrics.get("technical_density"),
                        "avg_sentence_length": doc_metrics.get("avg_sentence_length"),
                        "sampled": doc_metrics.get("sampled", False)
                    }

                    # Insert document metadata
                    doc_meta_chunk = f"{doc_id}_DOC_META"
                    meta_embedding = [0.0] * self.embedding_model.output_dimensionality

                    collection.add(
                        ids=[doc_meta_chunk],
                        embeddings=[meta_embedding],
                        documents=["DOCUMENT_METADATA"],
                        metadatas=[doc_level_metadata]
                    )
                    self._doc_map[f"doc_meta::{doc_id}"] = doc_level_metadata

                    # Insert chunks in batches
                    batch_size = 50
                    
                    for i in range(0, len(nodes), batch_size):
                        batch_end = min(i + batch_size, len(nodes))
                        
                        chunk_ids = [f"{doc_id}_chunk_{j}" for j in range(i, batch_end)]
                        batch_embeddings = chunk_embeddings[i:batch_end]
                        batch_texts = chunk_texts[i:batch_end]
                        
                        chunk_metadatas = []
                        for j in range(i, batch_end):
                            chunk_metadata = doc.metadata.copy() if doc.metadata else {}
                            chunk_metadata.update({
                                "doc_id": doc_id,
                                "chunk_index": j,
                                "is_doc_meta": False
                            })
                            chunk_metadatas.append(chunk_metadata)
                        
                        logger.info(f"Inserting batch {i//batch_size + 1}...")
                        
                        self.vector_store._collection.add(
                            ids=chunk_ids,
                            embeddings=batch_embeddings,
                            documents=batch_texts,
                            metadatas=chunk_metadatas
                        )
                        await asyncio.sleep(0.1)

                    docs_processed_successfully.append({
                        "file_id": doc_id,
                        "filename": doc.metadata.get("filename"),
                    })
                    
                    # Update mapping
                    md = getattr(doc, "metadata", {}) or {}
                    if md.get("filename"): 
                        self._doc_map[f"filename::{md['filename']}"] = doc_id
                    if md.get("file_id"):
                        self._doc_map[f"file_id::{md['file_id']}"] = doc_id

                # Finalization
                self._save_doc_map()
                logger.info(f"✅ Saved doc_map with {len(self._doc_map)} entries")
                        
                persist_dir = self.config.get("persist_directory", "./.cache/llamaindex_index")
                self.index.storage_context.persist(persist_dir=persist_dir)
                
                logger.info(f"✅ Successfully added {len(documents)} documents")

                return {
                    "message": "All documents processed successfully",
                    "uploaded_files": docs_processed_successfully
                }

            except Exception as e:
                logger.error(f"❌ Attempt {attempt + 1} failed: {e}", exc_info=True)
                if attempt < max_retries - 1:
                    logger.info(f"Retrying in {retry_delay} seconds...")
                    await asyncio.sleep(retry_delay)
                    retry_delay *= 2
                else:
                    logger.error(f"❌ All {max_retries} attempts failed")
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


    def rerank_chunks_with_sentence_scores(
        self, 
        scored_chunks: List[Dict], 
        query_text: str,
        chunk_texts: List[str],
        chunk_weight: float = 0.6,  # Changed from 0.5
        keyword_weight: float = 0.4   # Changed from 0.2
    ) -> List[Dict]:
        """
        Rerank chunks using keyword matching only (no additional embeddings).
        Much faster and cheaper than sentence-level embedding.
        
        Args:
            scored_chunks: List of chunks with initial similarity scores
            query_text: Original query text for keyword extraction
            chunk_texts: Actual text content for each chunk
            chunk_weight: Weight for original chunk score (default 0.6)
            keyword_weight: Weight for keyword boost only (default 0.4)
            
        Returns:
            Reranked list of chunks with boosted scores
        """
        logger.info("🔍 Starting keyword-based reranking (no additional embeddings)...")
        
        # Extract important keywords from query
        keywords = self.extract_query_keywords(query_text)
        logger.info(f"  📌 Extracted keywords: {keywords}")
        
        reranked_chunks = []
        
        for chunk in scored_chunks:
            chunk_idx = chunk['index']
            chunk_text = chunk_texts[chunk_idx]
            original_similarity = chunk['similarity']
            
            # Calculate keyword boost (returns base_score + boost)
            keyword_boosted = self.keyword_boost_score(chunk_text, keywords, original_similarity)
            
            # Extract just the boost amount
            boost_amount = keyword_boosted - original_similarity
            
            # Apply weighted boost to original score
            boosted_score = original_similarity + (boost_amount * keyword_weight)
            boosted_score = np.clip(boosted_score, 0.0, 1.0)
            
            # Store scores for analysis
            chunk['original_score'] = original_similarity
            chunk['keyword_score'] = keyword_boosted
            chunk['boost_amount'] = boost_amount
            chunk['boosted_score'] = float(boosted_score)
            chunk['reranked'] = True
            
            # Log significant boosts (indicates specific match found)
            if boosted_score > original_similarity + 0.05:
                logger.info(f"  📈 Chunk {chunk_idx}: {original_similarity:.3f} -> {boosted_score:.3f} "
                        f"(boost: +{boost_amount:.3f}, weighted: +{boost_amount * keyword_weight:.3f})")
            
            reranked_chunks.append(chunk)
        
        # Re-sort by boosted score
        reranked_chunks.sort(key=lambda x: x['boosted_score'], reverse=True)
        
        logger.info(f"✅ Reranked {len(reranked_chunks)} chunks using keyword matching only")
        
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
            if not embeddings or len(embeddings) == 0:
                return 0.0
            
            # Calculate similarities for sample
            embeddings_array = np.array(embeddings)
            norms_query = np.linalg.norm(query_embedding)
            norms_docs = np.linalg.norm(embeddings_array, axis=1)
            dot_products = np.dot(embeddings_array, query_embedding)
            
            similarities = dot_products / (norms_docs * norms_query)
            similarities = np.clip(similarities, 0.0, 1.0)
            
            # Take average of top 5 (or all if fewer than 5)
            top_k = min(5, len(similarities))
            top_scores = np.sort(similarities)[-top_k:]
            avg_relevance = float(np.mean(top_scores))
            
            logger.debug(f"  🔍 Doc {doc_id} relevance score: {avg_relevance:.3f} "
                        f"(sampled {len(embeddings)} chunks)")
            
            return avg_relevance
            
        except Exception as e:
            logger.error(f"Failed to calculate document relevance for {doc_id}: {e}")
            return 0.5  # Return neutral score on error
    
    def get_top_k_chunks(self, query_text: str, document_ids: List[str], base_min_dist: float = 0.75) -> dict:
        try:
            if not document_ids:
                return {}

            collection = self.vector_store._collection
            
            # Generate query embedding once
            query_embedding = np.array(self.embedding_model.get_text_embedding(query_text))
            
            # ENHANCEMENT #3: Dynamic threshold based on query characteristics
            min_dist = self.get_adaptive_threshold(query_text, base_threshold=base_min_dist)
            
            relevant_embeddings = {}
            
            for doc_id in document_ids:

                doc_relevance = self._get_document_relevance(query_embedding, doc_id, collection)

                metadata_chunks= f"{doc_id}_DOC_META"
                logger.info(f"the id of the chunks i am looking for!: {doc_id}_DOC_META")
                meta_results = collection.get(
                    ids=[metadata_chunks],
                    include=["metadatas"]
                )

                document_name = meta_results["metadatas"][0].get('filename')



                if not meta_results or not meta_results.get("metadatas"):
                    logger.error(f"No metadata chunk found for doc_id: {doc_id}")

                    doc_metadata = {
                        "doc_id": doc_id,
                        "doc_length_class": "medium",
                        "total_chunks": None
                    }
                    doc_length_class = "medium"
                else:
                    doc_metadata = meta_results["metadatas"][0]
                    doc_length_class = doc_metadata.get("doc_length_class", "medium")

                config = self._calculate_adaptive_k(doc_metadata, doc_length_class)

                if doc_relevance < 0.70:
                    config['max_k'] = int(config['max_k'] * 0.5)  # Cut max_k in half
                    config['min_k'] = max(1, int(config['min_k'] * 0.5))  # Cut min_k in half
                    config['initial_threshold'] += 0.10  # Raise threshold significantly
                    logger.info(f"📉 Low relevance ({doc_relevance:.3f}) for doc {doc_id}: "
                    f"Reduced k to {config['min_k']}-{config['max_k']}, "
                    f"raised threshold to {config['initial_threshold']:.2f}")

                elif doc_relevance < 0.75:
                    # Medium-low relevance: be somewhat stricter
                    config['max_k'] = int(config['max_k'] * 0.7)
                    config['min_k'] = max(1, int(config['min_k'] * 0.8))
                    config['initial_threshold'] += 0.05
                    logger.info(f"📊 Medium-low relevance ({doc_relevance:.3f}) for doc {doc_id}: "
                            f"Reduced k to {config['min_k']}-{config['max_k']}, "
                            f"raised threshold to {config['initial_threshold']:.2f}")
                else:
                    # High relevance: use normal settings
                    logger.info(f"✅ High relevance ({doc_relevance:.3f}) for doc {doc_id}: "
                            f"Using normal k range {config['min_k']}-{config['max_k']}")

                logger.info(f"Doc {doc_id} ({doc_length_class}): "
                            f"k range [{config['min_k']} -- {config['max_k']}], "
                            f"threshold {config['initial_threshold']:.2f}")


                # Fetch all chunks for this document with proper operator
                results = collection.get(
                    where={
                        "$and": [
                            {"doc_id": doc_id},
                            {"is_doc_meta": False}
                        ]
                    },
                    include=["metadatas", "embeddings", "documents"]
                )
                
                # ✅ FIX: Check if results exist and have data properly
                if results is None:
                    logger.warning(f"No results returned for doc_id: {doc_id}")
                    continue
                    
                embeddings = results.get("embeddings")
                if embeddings is None or len(embeddings) == 0:
                    logger.info(f"No chunks found for doc_id: {doc_id}")
                    continue
                
                # Extract document metadata
                num_chunks = len(embeddings)
                logger.info(f"Processing doc_id {doc_id}: {num_chunks} chunks")
                
                # Vectorized cosine similarity calculation
                embeddings_array = np.array(embeddings)
                
                norms_query = np.linalg.norm(query_embedding)
                norms_docs = np.linalg.norm(embeddings_array, axis=1)
                dot_products = np.dot(embeddings_array, query_embedding)
                
                similarities = dot_products / (norms_docs * norms_query)
                similarities = np.clip(similarities, 0.0, 1.0)
                
                # Create scored chunks
                scored_chunks = [
                    {
                        "similarity": float(sim), 
                        "embedding": emb, 
                        "text": results['documents'][i],
                        "index": i
                        }
                    for i, (sim, emb) in enumerate(zip(similarities, embeddings_array))
                ]
                
                # Sort by initial similarity
                scored_chunks.sort(key=lambda x: x["similarity"], reverse=True)
                
                # ENHANCEMENT #2: Sentence-level reranking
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
                    # After reranking, use boosted_score as the similarity
                    for chunk in scored_chunks:
                        chunk['similarity'] = chunk.get('boosted_score', chunk['similarity'])
                
                # Adaptive k selection based on document characteristics
                #threshold selection
                if doc_length_class == 'short':
                    final_k = num_chunks
                    final_threshold = 0.0
                    logger.info(f"Short document: returning all {final_k} chunks")
                else:
                    # Define k ranges based on document length
                    k_config = {
                        'medium': {'max_k': 15, 'min_k': 8, 'initial_threshold': min_dist},
                        'long': {'max_k': 25, 'min_k': 15, 'initial_threshold': min_dist},
                        'extra long': {'max_k': 50, 'min_k': 25, 'initial_threshold': min_dist}
                    }
                    
                    config = k_config.get(doc_length_class, k_config['medium'])
                    
                    # Use adjusted threshold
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
                
                # Extract top-k chunks
                top_chunks = scored_chunks[:final_k]
                embeddings_only = [chunk['embedding'].tolist() for chunk in top_chunks]
                
                # ✅ Extract the actual text content for top-k chunks
                top_chunk_texts = [chunk_texts[chunk['index']] for chunk in top_chunks] if chunk_texts else []

                # Debug logging
                for i, chunk in enumerate(scored_chunks[:10]):  # Top 10
                    if chunk_texts and chunk['index'] < len(chunk_texts):
                        chunk_text = chunk_texts[chunk['index']]
                        logger.info(f"Rank {i+1}: Score={chunk['similarity']:.3f} | Preview: {chunk_text[:100]}...")
                
                # Store with enhanced metadata
                relevant_embeddings[doc_id] = {
                    "embeddings": embeddings_only,
                    "texts": top_chunk_texts,
                    "filename": document_name,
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
                        # Include document characteristics for analysis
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


            # Final output
            result = {
                "texts": all_texts, 
                "totalChunkNum": total_chunk_num,
                "per_document_metadata": relevant_embeddings  # Optional: keep detailed metadata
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

            collection = self.vector_store._collection
            result_documents = []
            
            for doc_id in document_ids:
                # Get document metadata first
                metadata_chunk_id = f"{doc_id}_DOC_META"
                meta_results = collection.get(
                    ids=[metadata_chunk_id],
                    include=["metadatas"]
                )
                
                document_name = "Unknown Document"
                if meta_results and meta_results.get("metadatas"):
                    document_name = meta_results["metadatas"][0].get("filename", doc_id)
                
                # Query for this specific document's chunks (exclude metadata chunk)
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
                        "chunks": []
                    })
                    continue

                # Build list of (chunk_index, content) tuples for sorting
                chunk_data = []
                metadatas = results.get('metadatas', [])
                documents = results.get('documents', [])
                
                # ChromaDB returns parallel arrays - metadatas[i] corresponds to documents[i]
                for i, metadata in enumerate(metadatas):
                    try:
                        chunk_no = metadata.get("chunk_index")
                        # Only process if chunk_index exists (skip metadata chunks)
                        if chunk_no is not None:
                            content = documents[i] if i < len(documents) else ""
                            chunk_data.append((chunk_no, content))
                    except (IndexError, ValueError) as e:
                        logger.error(f"Error processing chunk {i} for doc_id {doc_id}: {e}")
                        
                # Sort by chunk_index and extract just the content
                chunk_data.sort(key=lambda x: x[0])
                sorted_chunks = [content for _, content in chunk_data]
                
                logger.info(f"Retrieved {len(sorted_chunks)} chunks for {document_name}")
                
                result_documents.append({
                    "document_name": document_name,
                    "chunks": sorted_chunks
                })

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
            
            collection = self.vector_store._collection
            deleted_count = 0
            
            for doc_id in document_ids:
                if not doc_id:
                    continue
                
                logger.info(f"Attempting to delete doc_id: {doc_id}")
                
                # Step 1: Get ALL IDs for this document (both content and metadata)
                # Use simpler query - just match doc_id
                try:
                    results = collection.get(
                        where={"doc_id": doc_id},
                        include=["metadatas"]  # Include metadatas to verify what we're deleting
                    )
                    
                    chunk_ids_to_delete = results.get('ids', [])
                    
                    if not chunk_ids_to_delete:
                        # Try alternative: query by chunk ID pattern
                        all_results = collection.get(include=["metadatas"])
                        chunk_ids_to_delete = [
                            id for id, meta in zip(all_results.get('ids', []), all_results.get('metadatas', []))
                            if meta.get('doc_id') == doc_id or id.startswith(f"{doc_id}_")
                        ]
                    
                    if chunk_ids_to_delete:
                        logger.info(f"Found {len(chunk_ids_to_delete)} chunks to delete for {doc_id}")
                        logger.debug(f"Chunk IDs: {chunk_ids_to_delete[:5]}...")  # Log first 5
                        
                        # Delete from ChromaDB
                        collection.delete(ids=chunk_ids_to_delete)
                        deleted_count += 1
                        logger.info(f"✅ Deleted {len(chunk_ids_to_delete)} chunks for doc_id: {doc_id}")
                    else:
                        logger.warning(f"No chunks found for doc_id: {doc_id}")
                    
                except Exception as e:
                    logger.error(f"Failed to delete chunks from ChromaDB for {doc_id}: {e}", exc_info=True)
                    continue
                
                # Step 2: Delete from LlamaIndex's docstore (if it exists there)
                try:
                    if hasattr(self.index, 'docstore') and self.index.docstore:
                        if doc_id in self.index.docstore.docs:
                            self.index.docstore.delete_document(doc_id)
                            logger.debug(f"Deleted {doc_id} from docstore")
                except Exception as e:
                    logger.debug(f"Could not delete from docstore (may not exist): {e}")
                
                # Step 3: Try delete_ref_doc (for LlamaIndex internal tracking)
                try:
                    self.index.delete_ref_doc(doc_id, delete_from_docstore=True)
                    logger.debug(f"Deleted ref_doc for {doc_id}")
                except Exception as e:
                    logger.debug(f"Could not delete ref_doc (may not exist): {e}")
                
                # Step 4: Clean up doc_map thoroughly
                keys_to_remove = []
                
                # Find all keys associated with this doc_id
                for key, value in list(self._doc_map.items()):
                    if value == doc_id or key.endswith(f"::{doc_id}"):
                        keys_to_remove.append(key)
                
                # Remove found keys
                for key in keys_to_remove:
                    self._doc_map.pop(key, None)
                    logger.debug(f"Removed doc_map entry: {key}")
                
                logger.info(f"Cleaned up {len(keys_to_remove)} doc_map entries for {doc_id}")
            
            # Step 5: Persist all changes
            persist_dir = self.config.get("persist_directory", "./.cache/llamaindex_index")
            
            # Save doc_map
            self._save_doc_map()
            logger.info("Saved updated doc_map")
            
            # Persist storage context (may not be needed but doesn't hurt)
            try:
                self.index.storage_context.persist(persist_dir=persist_dir)
                logger.debug("Persisted storage context")
            except Exception as e:
                logger.debug(f"Could not persist storage context: {e}")
            
            logger.info(f"✅ Successfully deleted {deleted_count}/{len(document_ids)} documents from index")
            
            # Verification step (optional but helpful for debugging)
            if deleted_count > 0:
                self._verify_deletion(document_ids)

        except Exception as e:
            logger.error(f"❌ Failed to delete documents: {e}", exc_info=True)
            raise


    def _verify_deletion(self, document_ids: List[str]) -> None:
        """Verify that documents were actually deleted"""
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
        "model_name": "gemini-2.5-pro"
    },
    "retrieval": {
        "top_k": 5,
        "similarity_threshold": 0.8
    },
    "chunk_size": 650,
    "chunk_overlap": 70,
    "persist_directory": "./.cache/llamaindex_index"
}

class OptimizedAsyncEmbeddingProcessor:
    """
    High-performance async embedding processor with true parallelization.
    Can achieve 10-50x speedup depending on your embedding API.
    """
    
    def __init__(
        self,
        embedding_model,
        max_concurrent: int = 20,  # Increased from 5
        retry_attempts: int = 3,
        retry_delay: float = 0.5
    ):
        """
        Initialize the optimized embedding processor.
        
        Args:
            embedding_model: The embedding model instance to use
            max_concurrent: Maximum number of concurrent embedding calls (default 20)
            retry_attempts: Number of retry attempts for failed embeddings
            retry_delay: Delay between retries in seconds
        """
        self.embedding_model = embedding_model
        self.max_concurrent = max_concurrent
        self.retry_attempts = retry_attempts
        self.retry_delay = retry_delay
        self.executor = ThreadPoolExecutor(max_workers=max_concurrent)
    
    async def _embed_single_with_retry(self, text: str, index: int) -> Tuple[int, List[float]]:
        """
        Embed a single text with retry logic using thread pool.
        
        Args:
            text: Text to embed
            index: Original index of the text
            
        Returns:
            Tuple of (index, embedding_vector)
        """
        loop = asyncio.get_event_loop()
        
        for attempt in range(self.retry_attempts):
            try:
                # Run embedding in thread pool for true parallelization
                embedding = await loop.run_in_executor(
                    self.executor,
                    self.embedding_model.get_text_embedding,
                    text
                )
                return (index, embedding)
            except Exception as e:
                if attempt < self.retry_attempts - 1:
                    logger.warning(f"Retry {attempt + 1} for chunk {index}: {e}")
                    await asyncio.sleep(self.retry_delay * (attempt + 1))
                else:
                    logger.error(f"Failed to embed chunk {index} after {self.retry_attempts} attempts: {e}")
                    # Return zero vector as fallback
                    dim = getattr(self.embedding_model, 'output_dimensionality', 768)
                    return (index, [0.0] * dim)
    
    async def generate_embeddings_batch(
        self,
        texts: List[str],
        show_progress: bool = False
    ) -> List[List[float]]:
        """
        Generate embeddings for all texts concurrently with controlled parallelism.
        
        Args:
            texts: List of text strings to embed
            show_progress: Whether to log progress
            
        Returns:
            List of embedding vectors in the same order as input texts
        """
        if not texts:
            return []
        
        if show_progress:
            logger.info(f"🚀 Processing {len(texts)} texts with {self.max_concurrent} concurrent workers...")
        
        # Create all tasks at once
        tasks = [
            self._embed_single_with_retry(text, idx)
            for idx, text in enumerate(texts)
        ]
        
        # Process all tasks concurrently with semaphore control
        semaphore = asyncio.Semaphore(self.max_concurrent)
        
        async def process_with_semaphore(task):
            async with semaphore:
                return await task
        
        # Execute all tasks with progress tracking
        all_results = []
        completed = 0
        
        for coro in asyncio.as_completed([process_with_semaphore(t) for t in tasks]):
            result = await coro
            all_results.append(result)
            completed += 1
            
            if show_progress and completed % 10 == 0:
                logger.info(f"  Progress: {completed}/{len(texts)} embeddings generated...")
        
        # Sort by original index and extract embeddings
        all_results.sort(key=lambda x: x[0])
        embeddings = [embedding for _, embedding in all_results]
        
        return embeddings
    
    def __del__(self):
        """Cleanup thread pool on deletion"""
        try:
            self.executor.shutdown(wait=False)
        except:
            pass


class HybridOptimizedProcessor:
    """
    Combines batching with async processing for maximum throughput.
    Best for APIs with rate limits - processes in controlled batches.
    """
    
    def __init__(
        self,
        embedding_model,
        batch_size: int = 20,  # Process 20 at a time
        max_concurrent: int = 10,  # 10 concurrent within each batch
        delay_between_batches: float = 0.5  # Delay between batches for rate limiting
    ):
        self.embedding_model = embedding_model
        self.batch_size = batch_size
        self.max_concurrent = max_concurrent
        self.delay_between_batches = delay_between_batches
        self.executor = ThreadPoolExecutor(max_workers=max_concurrent)
    
    async def _embed_batch_concurrent(self, batch: List[Tuple[int, str]]) -> List[Tuple[int, List[float]]]:
        """Process a batch of texts concurrently"""
        loop = asyncio.get_event_loop()
        
        async def embed_one(idx, text):
            try:
                embedding = await loop.run_in_executor(
                    self.executor,
                    self.embedding_model.get_text_embedding,
                    text
                )
                return (idx, embedding)
            except Exception as e:
                logger.error(f"Failed to embed chunk {idx}: {e}")
                dim = getattr(self.embedding_model, 'output_dimensionality', 768)
                return (idx, [0.0] * dim)
        
        tasks = [embed_one(idx, text) for idx, text in batch]
        return await asyncio.gather(*tasks)
    
    async def generate_embeddings_batch(
        self,
        texts: List[str],
        show_progress: bool = False
    ) -> List[List[float]]:
        """
        Generate embeddings in controlled batches with concurrent processing.
        
        Args:
            texts: List of text strings to embed
            show_progress: Whether to log progress
            
        Returns:
            List of embedding vectors in the same order as input texts
        """
        if not texts:
            return []
        
        # Create batches
        indexed_texts = list(enumerate(texts))
        batches = [
            indexed_texts[i:i + self.batch_size]
            for i in range(0, len(indexed_texts), self.batch_size)
        ]
        
        if show_progress:
            logger.info(f"🚀 Processing {len(texts)} texts in {len(batches)} batches "
                       f"({self.max_concurrent} concurrent per batch)...")
        
        all_results = []
        for i, batch in enumerate(batches):
            if show_progress:
                logger.info(f"  Processing batch {i+1}/{len(batches)} ({len(batch)} texts)...")
            
            # Process batch concurrently
            batch_results = await self._embed_batch_concurrent(batch)
            all_results.extend(batch_results)
            
            # Rate limiting delay between batches (except for last batch)
            if i < len(batches) - 1 and self.delay_between_batches > 0:
                await asyncio.sleep(self.delay_between_batches)
        
        # Sort by original index and extract embeddings
        all_results.sort(key=lambda x: x[0])
        embeddings = [embedding for _, embedding in all_results]
        
        return embeddings
    
    def __del__(self):
        """Cleanup thread pool"""
        try:
            self.executor.shutdown(wait=False)
        except:
            pass


# Quick benchmark function to test different configurations
async def benchmark_embedding_processors(
    embedding_model,
    test_texts: List[str],
    configs: List[dict]
):
    """
    Benchmark different processor configurations.
    
    Example usage:
        configs = [
            {"name": "Simple", "processor": SimpleBatchEmbeddingProcessor, "kwargs": {"batch_size": 10}},
            {"name": "Optimized", "processor": OptimizedAsyncEmbeddingProcessor, "kwargs": {"max_concurrent": 20}},
            {"name": "Hybrid", "processor": HybridOptimizedProcessor, "kwargs": {"batch_size": 20, "max_concurrent": 10}}
        ]
        await benchmark_embedding_processors(model, texts[:50], configs)
    """
    results = []
    
    for config in configs:
        processor_class = config["processor"]
        kwargs = config.get("kwargs", {})
        name = config.get("name", processor_class.__name__)
        
        processor = processor_class(embedding_model, **kwargs)
        
        start = time.time()
        embeddings = await processor.generate_embeddings_batch(test_texts, show_progress=False)
        elapsed = time.time() - start
        
        throughput = len(test_texts) / elapsed
        
        results.append({
            "name": name,
            "time": elapsed,
            "throughput": throughput,
            "embeddings_count": len(embeddings)
        })
        
        logger.info(f"✅ {name}: {elapsed:.2f}s ({throughput:.1f} emb/sec)")
    
    return results