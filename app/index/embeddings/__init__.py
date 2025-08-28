"""Embedding providers for RAGStack."""

from app.index.embeddings.base import (
    BaseEmbeddingProvider,
    EmbeddingConfig,
    EmbeddingResult,
    EmbeddingError,
    embedding_registry,
)

# Import providers to trigger registration
from app.index.embeddings.openai_provider import OpenAIEmbeddingProvider, create_openai_provider
from app.index.embeddings.sbert_provider import (
    SentenceTransformersProvider,
    create_sbert_provider,
    create_fast_provider,
    create_quality_provider,
)

__all__ = [
    "BaseEmbeddingProvider",
    "EmbeddingConfig", 
    "EmbeddingResult",
    "EmbeddingError",
    "embedding_registry",
    "OpenAIEmbeddingProvider",
    "create_openai_provider",
    "SentenceTransformersProvider", 
    "create_sbert_provider",
    "create_fast_provider",
    "create_quality_provider",
]