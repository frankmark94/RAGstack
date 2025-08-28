"""Index manager for orchestrating embedding and vector storage operations."""

import time
from typing import Any, Dict, List, Optional, Tuple

from app.config.settings import settings
from app.index.embeddings.base import BaseEmbeddingProvider, embedding_registry
from app.index.vector_stores.base import BaseVectorStore, VectorDocument, vector_store_registry
from app.ingest.chunkers.base import Chunk
from app.observability.logging import get_logger
from app.observability.metrics import RAGMetrics
from app.observability.tracing import trace_function, tracing

logger = get_logger("ragstack.index.manager")


class IndexManager:
    """Manages the complete indexing pipeline from chunks to vector storage."""
    
    def __init__(
        self,
        embedding_provider: Optional[BaseEmbeddingProvider] = None,
        vector_store: Optional[BaseVectorStore] = None,
        batch_size: int = 100,
    ):
        self.embedding_provider = embedding_provider
        self.vector_store = vector_store
        self.batch_size = batch_size
        self.logger = logger
        
        # Initialize providers if not provided
        if not self.embedding_provider:
            self.embedding_provider = self._create_default_embedding_provider()
        
        if not self.vector_store:
            self.vector_store = self._create_default_vector_store()
    
    def _create_default_embedding_provider(self) -> BaseEmbeddingProvider:
        """Create default embedding provider based on settings."""
        provider_name = settings.embeddings_provider.value
        
        if provider_name == "openai":
            from app.index.embeddings.openai_provider import create_openai_provider
            return create_openai_provider()
        elif provider_name in ["sbert", "sentence-transformers"]:
            from app.index.embeddings.sbert_provider import create_sbert_provider
            return create_sbert_provider()
        else:
            # Try registry
            try:
                from app.index.embeddings.base import EmbeddingConfig
                config = EmbeddingConfig(model="all-MiniLM-L6-v2")
                return embedding_registry.create_provider(provider_name, config)
            except Exception as e:
                logger.warning(f"Failed to create {provider_name} provider: {e}")
                # Fallback to sentence-transformers
                from app.index.embeddings.sbert_provider import create_sbert_provider
                return create_sbert_provider()
    
    def _create_default_vector_store(self) -> BaseVectorStore:
        """Create default vector store based on settings."""
        store_name = settings.vector_store.value
        
        if store_name == "chroma":
            from app.index.vector_stores.chroma_adapter import create_chroma_store
            return create_chroma_store()
        elif store_name in ["postgres", "pgvector"]:
            from app.index.vector_stores.postgres_adapter import create_postgres_store
            return create_postgres_store()
        else:
            # Try registry
            try:
                from app.index.vector_stores.base import VectorStoreConfig
                config = VectorStoreConfig(collection_name="ragstack")
                return vector_store_registry.create_store(store_name, config)
            except Exception as e:
                logger.warning(f"Failed to create {store_name} store: {e}")
                # Fallback to Chroma
                from app.index.vector_stores.chroma_adapter import create_chroma_store
                return create_chroma_store()
    
    async def initialize(self) -> None:
        """Initialize embedding provider and vector store."""
        logger.info("Initializing index manager")
        
        # Initialize vector store
        await self.vector_store.initialize()
        
        # Verify embedding dimensions match vector store
        embedding_dims = self.embedding_provider.get_dimensions()
        if self.vector_store.config.dimensions and self.vector_store.config.dimensions != embedding_dims:
            logger.warning(
                f"Dimension mismatch: embedding provider has {embedding_dims} dimensions, "
                f"vector store expects {self.vector_store.config.dimensions}"
            )
        
        logger.info(
            f"Index manager initialized - "
            f"Embeddings: {self.embedding_provider.__class__.__name__} "
            f"({embedding_dims}d), "
            f"Vector Store: {self.vector_store.__class__.__name__}"
        )
    
    async def close(self) -> None:
        """Close connections and cleanup resources."""
        if hasattr(self.embedding_provider, 'close'):
            await self.embedding_provider.close()
        
        if self.vector_store:
            await self.vector_store.close()
        
        logger.info("Index manager closed")
    
    async def __aenter__(self):
        """Async context manager entry."""
        await self.initialize()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        await self.close()
    
    @trace_function("index_chunks", "indexing")
    async def index_chunks(
        self, 
        chunks: List[Chunk], 
        show_progress: bool = True,
        update_existing: bool = True,
    ) -> Dict[str, Any]:
        """
        Index a list of chunks by generating embeddings and storing in vector database.
        
        Args:
            chunks: List of chunks to index
            show_progress: Whether to show progress information
            update_existing: Whether to update existing documents
            
        Returns:
            Dictionary with indexing statistics
        """
        if not chunks:
            logger.warning("No chunks provided for indexing")
            return {"chunks_processed": 0, "chunks_stored": 0, "duration": 0.0}
        
        logger.info(f"Starting indexing of {len(chunks)} chunks")
        start_time = time.time()
        
        # Ensure we're initialized
        if not self.vector_store._is_initialized:
            await self.initialize()
        
        total_processed = 0
        total_stored = 0
        total_tokens = 0
        embedding_time = 0.0
        storage_time = 0.0
        
        # Process chunks in batches
        for i in range(0, len(chunks), self.batch_size):
            batch_chunks = chunks[i:i + self.batch_size]
            
            if show_progress:
                logger.info(f"Processing batch {i//self.batch_size + 1}/{(len(chunks)-1)//self.batch_size + 1} ({len(batch_chunks)} chunks)")
            
            try:
                with tracing.trace_operation(f"index_batch_{i//self.batch_size + 1}", "indexing"):
                    # Generate embeddings for batch
                    texts = [chunk.content for chunk in batch_chunks]
                    
                    embed_start = time.time()
                    embedding_result = await self.embedding_provider.batch_embed_texts(
                        texts, 
                        show_progress=False
                    )
                    embed_duration = time.time() - embed_start
                    embedding_time += embed_duration
                    
                    # Create vector documents
                    vector_documents = []
                    for chunk, embedding in zip(batch_chunks, embedding_result.embeddings):
                        vector_doc = VectorDocument.from_chunk(chunk, embedding)
                        vector_documents.append(vector_doc)
                    
                    # Store in vector database
                    storage_start = time.time()
                    await self.vector_store.upsert(vector_documents)
                    storage_duration = time.time() - storage_start
                    storage_time += storage_duration
                    
                    total_processed += len(batch_chunks)
                    total_stored += len(vector_documents)
                    total_tokens += embedding_result.total_tokens
                    
                    logger.debug(
                        f"Batch {i//self.batch_size + 1} complete: "
                        f"{len(batch_chunks)} chunks, "
                        f"{embedding_result.total_tokens} tokens, "
                        f"{embed_duration:.2f}s embed + {storage_duration:.2f}s storage"
                    )
            
            except Exception as e:
                logger.error(f"Failed to process batch {i//self.batch_size + 1}: {e}")
                # Continue with next batch rather than failing completely
                continue
        
        total_duration = time.time() - start_time
        
        # Collect statistics
        stats = {
            "chunks_processed": total_processed,
            "chunks_stored": total_stored,
            "total_tokens": total_tokens,
            "duration": total_duration,
            "embedding_time": embedding_time,
            "storage_time": storage_time,
            "chunks_per_second": total_processed / total_duration if total_duration > 0 else 0,
            "tokens_per_second": total_tokens / total_duration if total_duration > 0 else 0,
            "embedding_provider": self.embedding_provider.__class__.__name__,
            "vector_store": self.vector_store.__class__.__name__,
            "batch_size": self.batch_size,
        }
        
        # Track metrics
        RAGMetrics.track_embedding(
            provider=self.embedding_provider.__class__.__name__,
            token_count=total_tokens,
            duration=embedding_time,
            success=total_processed > 0
        )
        
        logger.info(
            f"Indexing complete: {total_processed} chunks indexed in {total_duration:.2f}s "
            f"({total_processed/total_duration:.1f} chunks/s, {total_tokens} tokens)"
        )
        
        return stats
    
    @trace_function("search_similar", "search")
    async def search_similar(
        self,
        query: str,
        top_k: int = 10,
        filters: Optional[List] = None,
        include_content: bool = True,
        include_embeddings: bool = False,
        min_score: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """
        Search for similar documents using text query.
        
        Args:
            query: Text query to search for
            top_k: Number of results to return
            filters: Optional filters to apply
            include_content: Whether to include document content
            include_embeddings: Whether to include embeddings
            min_score: Minimum similarity score threshold
            
        Returns:
            List of search results with metadata
        """
        if not self.vector_store._is_initialized:
            await self.initialize()
        
        logger.debug(f"Searching for: '{query}' (top_k={top_k})")
        
        # Generate embedding for query
        query_embedding = await self.embedding_provider.embed_query(query)
        
        # Create search query
        from app.index.vector_stores.base import SearchQuery
        search_query = SearchQuery(
            vector=query_embedding,
            top_k=top_k,
            filters=filters,
            include_content=include_content,
            include_embeddings=include_embeddings,
            min_score=min_score,
        )
        
        # Execute search
        search_results = await self.vector_store.search(search_query)
        
        # Convert to dictionaries for easier handling
        results = []
        for result in search_results:
            result_dict = {
                "id": result.id,
                "score": result.score,
                "metadata": result.metadata,
            }
            
            if result.content:
                result_dict["content"] = result.content
            
            if result.embedding:
                result_dict["embedding"] = result.embedding
            
            results.append(result_dict)
        
        logger.debug(f"Search returned {len(results)} results")
        
        return results
    
    async def get_stats(self) -> Dict[str, Any]:
        """Get comprehensive statistics about the index."""
        stats = {
            "embedding_provider": {
                "name": self.embedding_provider.__class__.__name__,
                "model_info": self.embedding_provider.get_model_info(),
            },
            "vector_store": await self.vector_store.get_stats(),
        }
        
        return stats
    
    async def health_check(self) -> Dict[str, Any]:
        """Perform health check on all components."""
        health = {
            "status": "healthy",
            "components": {}
        }
        
        try:
            # Check vector store
            vs_health = await self.vector_store.health_check()
            health["components"]["vector_store"] = vs_health
            
            # Check embedding provider (if it has a health check method)
            if hasattr(self.embedding_provider, 'health_check'):
                ep_health = await self.embedding_provider.health_check()
                health["components"]["embedding_provider"] = ep_health
            else:
                health["components"]["embedding_provider"] = {
                    "status": "healthy",
                    "provider": self.embedding_provider.__class__.__name__,
                }
            
            # Overall status
            if vs_health.get("status") != "healthy":
                health["status"] = "unhealthy"
                health["error"] = "Vector store unhealthy"
            
        except Exception as e:
            health["status"] = "unhealthy"
            health["error"] = str(e)
        
        return health
    
    async def reindex(
        self, 
        chunks: List[Chunk],
        clear_existing: bool = False,
        show_progress: bool = True,
    ) -> Dict[str, Any]:
        """
        Reindex all chunks, optionally clearing existing data.
        
        Args:
            chunks: Chunks to reindex
            clear_existing: Whether to clear existing data first
            show_progress: Whether to show progress
            
        Returns:
            Reindexing statistics
        """
        logger.info(f"Starting reindex of {len(chunks)} chunks (clear_existing={clear_existing})")
        
        if clear_existing:
            # Get all existing IDs and delete them
            try:
                count = await self.vector_store.count()
                if count > 0:
                    logger.info(f"Clearing {count} existing documents")
                    # Note: This is a simplified approach - in practice, you might want
                    # to implement batch deletion or collection recreation
                    logger.warning("Clear existing not fully implemented - will update existing documents")
            except Exception as e:
                logger.warning(f"Failed to clear existing data: {e}")
        
        # Perform indexing
        return await self.index_chunks(chunks, show_progress=show_progress)


def create_index_manager(
    embedding_provider: Optional[str] = None,
    vector_store: Optional[str] = None,
    batch_size: int = 100,
    **kwargs
) -> IndexManager:
    """
    Create index manager with specified providers.
    
    Args:
        embedding_provider: Name of embedding provider ("openai", "sbert", etc.)
        vector_store: Name of vector store ("chroma", "postgres", etc.)
        batch_size: Batch size for processing
        **kwargs: Additional configuration
        
    Returns:
        Configured IndexManager instance
    """
    embedding_prov = None
    vector_st = None
    
    # Create embedding provider if specified
    if embedding_provider:
        if embedding_provider == "openai":
            from app.index.embeddings.openai_provider import create_openai_provider
            embedding_prov = create_openai_provider(**kwargs)
        elif embedding_provider in ["sbert", "sentence-transformers"]:
            from app.index.embeddings.sbert_provider import create_sbert_provider
            embedding_prov = create_sbert_provider(**kwargs)
    
    # Create vector store if specified
    if vector_store:
        if vector_store == "chroma":
            from app.index.vector_stores.chroma_adapter import create_chroma_store
            vector_st = create_chroma_store(**kwargs)
        elif vector_store in ["postgres", "pgvector"]:
            from app.index.vector_stores.postgres_adapter import create_postgres_store
            vector_st = create_postgres_store(**kwargs)
    
    return IndexManager(
        embedding_provider=embedding_prov,
        vector_store=vector_st,
        batch_size=batch_size
    )