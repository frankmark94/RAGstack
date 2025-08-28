"""Indexing system for RAGStack - embeddings, vector stores, and management."""

# Import submodules to trigger registrations
import app.index.embeddings
import app.index.vector_stores

from app.index.manager import IndexManager, create_index_manager

# Re-export key classes and registries
from app.index.embeddings import (
    embedding_registry,
    create_openai_provider,
    create_sbert_provider,
    create_fast_provider,
    create_quality_provider,
)

from app.index.vector_stores import (
    vector_store_registry,
    create_chroma_store,
    create_postgres_store,
)

__all__ = [
    "IndexManager",
    "create_index_manager",
    "embedding_registry",
    "vector_store_registry",
    "create_openai_provider",
    "create_sbert_provider", 
    "create_fast_provider",
    "create_quality_provider",
    "create_chroma_store",
    "create_postgres_store",
]