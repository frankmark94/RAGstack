"""Vector stores for RAGStack."""

from app.index.vector_stores.base import (
    BaseVectorStore,
    VectorStoreConfig,
    VectorDocument,
    VectorSearchResult,
    SearchQuery,
    SearchFilter,
    DistanceMetric,
    VectorStoreError,
    vector_store_registry,
)

# Import adapters to trigger registration  
from app.index.vector_stores.chroma_adapter import ChromaVectorStore, create_chroma_store
from app.index.vector_stores.postgres_adapter import PostgresVectorStore, create_postgres_store

__all__ = [
    "BaseVectorStore",
    "VectorStoreConfig",
    "VectorDocument", 
    "VectorSearchResult",
    "SearchQuery",
    "SearchFilter",
    "DistanceMetric",
    "VectorStoreError",
    "vector_store_registry",
    "ChromaVectorStore",
    "create_chroma_store",
    "PostgresVectorStore", 
    "create_postgres_store",
]