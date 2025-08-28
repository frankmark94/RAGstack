"""Base classes and interfaces for vector stores."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, Union

from app.ingest.chunkers.base import Chunk
from app.observability.logging import get_logger
from app.observability.tracing import trace_function

logger = get_logger("ragstack.vector_stores")


class DistanceMetric(str, Enum):
    """Distance metrics for similarity search."""
    COSINE = "cosine"
    EUCLIDEAN = "euclidean"
    DOT_PRODUCT = "dot_product"
    MANHATTAN = "manhattan"


@dataclass
class VectorSearchResult:
    """Result from vector similarity search."""
    id: str
    score: float
    metadata: Dict[str, Any]
    content: Optional[str] = None
    embedding: Optional[List[float]] = None


@dataclass
class VectorDocument:
    """Document for vector storage."""
    id: str
    content: str
    embedding: List[float]
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    @classmethod
    def from_chunk(cls, chunk: Chunk, embedding: List[float]) -> 'VectorDocument':
        """Create VectorDocument from a Chunk and its embedding."""
        return cls(
            id=chunk.metadata.get("chunk_id", chunk.source),
            content=chunk.content,
            embedding=embedding,
            metadata=chunk.metadata
        )


@dataclass
class VectorStoreConfig:
    """Configuration for vector stores."""
    collection_name: str
    distance_metric: DistanceMetric = DistanceMetric.COSINE
    dimensions: Optional[int] = None
    index_type: str = "hnsw"  # or "flat", "ivf", etc.
    index_params: Dict[str, Any] = field(default_factory=dict)
    connection_params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SearchFilter:
    """Filter for vector search operations."""
    field: str
    operator: str  # "eq", "ne", "in", "not_in", "gt", "gte", "lt", "lte", "contains"
    value: Any
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert filter to dictionary representation."""
        return {
            "field": self.field,
            "operator": self.operator,
            "value": self.value
        }


@dataclass
class SearchQuery:
    """Query for vector search operations."""
    vector: List[float]
    top_k: int = 10
    filters: Optional[List[SearchFilter]] = None
    include_metadata: bool = True
    include_content: bool = True
    include_embeddings: bool = False
    min_score: Optional[float] = None
    
    def add_filter(self, field: str, operator: str, value: Any) -> None:
        """Add a filter to the query."""
        if self.filters is None:
            self.filters = []
        self.filters.append(SearchFilter(field, operator, value))


class VectorStoreError(Exception):
    """Base exception for vector store operations."""
    pass


class VectorStoreConnectionError(VectorStoreError):
    """Connection-related errors."""
    pass


class VectorStoreIndexError(VectorStoreError):
    """Index-related errors."""
    pass


class BaseVectorStore(ABC):
    """Abstract base class for vector stores."""
    
    def __init__(self, config: VectorStoreConfig):
        self.config = config
        self.logger = logger
        self._is_initialized = False
        self._stats = {
            "total_documents": 0,
            "total_queries": 0,
            "last_updated": None,
        }
    
    @abstractmethod
    async def initialize(self) -> None:
        """Initialize the vector store (create collections, indexes, etc.)."""
        pass
    
    @abstractmethod
    async def close(self) -> None:
        """Close connections and cleanup resources."""
        pass
    
    @abstractmethod
    async def upsert(self, documents: List[VectorDocument]) -> None:
        """
        Insert or update documents in the vector store.
        
        Args:
            documents: List of documents to upsert
            
        Raises:
            VectorStoreError: On upsert failure
        """
        pass
    
    @abstractmethod
    async def search(self, query: SearchQuery) -> List[VectorSearchResult]:
        """
        Perform vector similarity search.
        
        Args:
            query: Search query with vector and parameters
            
        Returns:
            List of search results ordered by similarity score
            
        Raises:
            VectorStoreError: On search failure
        """
        pass
    
    @abstractmethod
    async def delete(self, ids: List[str]) -> int:
        """
        Delete documents by IDs.
        
        Args:
            ids: List of document IDs to delete
            
        Returns:
            Number of documents actually deleted
            
        Raises:
            VectorStoreError: On deletion failure
        """
        pass
    
    @abstractmethod
    async def get_by_ids(self, ids: List[str]) -> List[Optional[VectorDocument]]:
        """
        Retrieve documents by IDs.
        
        Args:
            ids: List of document IDs
            
        Returns:
            List of documents (None for missing IDs)
            
        Raises:
            VectorStoreError: On retrieval failure
        """
        pass
    
    @abstractmethod
    async def count(self, filters: Optional[List[SearchFilter]] = None) -> int:
        """
        Count documents in the collection.
        
        Args:
            filters: Optional filters to apply
            
        Returns:
            Number of matching documents
            
        Raises:
            VectorStoreError: On count failure
        """
        pass
    
    async def exists(self) -> bool:
        """Check if the collection/index exists."""
        try:
            await self.count()
            return True
        except VectorStoreError:
            return False
    
    async def health_check(self) -> Dict[str, Any]:
        """
        Perform health check on the vector store.
        
        Returns:
            Health status information
        """
        try:
            start_time = __import__('time').time()
            
            # Test basic operations
            count = await self.count()
            
            # Test search with dummy vector if collection has data
            if count > 0:
                dummy_vector = [0.1] * (self.config.dimensions or 384)
                search_query = SearchQuery(vector=dummy_vector, top_k=1)
                await self.search(search_query)
            
            response_time = __import__('time').time() - start_time
            
            return {
                "status": "healthy",
                "collection_name": self.config.collection_name,
                "document_count": count,
                "response_time_ms": response_time * 1000,
                "initialized": self._is_initialized,
            }
            
        except Exception as e:
            return {
                "status": "unhealthy",
                "error": str(e),
                "collection_name": self.config.collection_name,
                "initialized": self._is_initialized,
            }
    
    async def get_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the vector store.
        
        Returns:
            Statistics dictionary
        """
        try:
            document_count = await self.count()
            self._stats["total_documents"] = document_count
        except:
            pass
        
        return {
            **self._stats,
            "collection_name": self.config.collection_name,
            "distance_metric": self.config.distance_metric.value,
            "dimensions": self.config.dimensions,
        }
    
    @trace_function("batch_upsert", "vector_store")
    async def batch_upsert(
        self,
        documents: List[VectorDocument],
        batch_size: int = 100,
        show_progress: bool = False
    ) -> None:
        """
        Upsert documents in batches.
        
        Args:
            documents: Documents to upsert
            batch_size: Size of each batch
            show_progress: Whether to show progress
        """
        if not documents:
            return
        
        # Process in batches
        for i in range(0, len(documents), batch_size):
            batch = documents[i:i + batch_size]
            
            if show_progress and len(documents) > batch_size:
                self.logger.info(f"Upserting batch {i//batch_size + 1} ({len(batch)} documents)")
            
            await self.upsert(batch)
        
        self.logger.info(f"Successfully upserted {len(documents)} documents")
    
    async def search_with_text(
        self,
        query_text: str,
        embedding_fn: callable,
        top_k: int = 10,
        filters: Optional[List[SearchFilter]] = None,
        **kwargs
    ) -> List[VectorSearchResult]:
        """
        Search using text query (requires embedding function).
        
        Args:
            query_text: Text query to search for
            embedding_fn: Function to convert text to embedding
            top_k: Number of results to return
            filters: Optional filters
            **kwargs: Additional search parameters
            
        Returns:
            Search results
        """
        # Generate embedding for query
        query_embedding = await embedding_fn(query_text)
        
        # Create search query
        search_query = SearchQuery(
            vector=query_embedding,
            top_k=top_k,
            filters=filters,
            **kwargs
        )
        
        return await self.search(search_query)
    
    def _validate_vector(self, vector: List[float]) -> None:
        """Validate vector dimensions and values."""
        if not vector:
            raise VectorStoreError("Empty vector provided")
        
        if self.config.dimensions and len(vector) != self.config.dimensions:
            raise VectorStoreError(
                f"Vector dimension mismatch: expected {self.config.dimensions}, got {len(vector)}"
            )
        
        # Check for invalid values
        for i, val in enumerate(vector):
            if not isinstance(val, (int, float)):
                raise VectorStoreError(f"Vector element {i} is not numeric: {type(val)}")
            
            if not (-1e6 < val < 1e6):  # Reasonable bounds
                raise VectorStoreError(f"Vector element {i} has extreme value: {val}")
    
    def _validate_documents(self, documents: List[VectorDocument]) -> None:
        """Validate document list."""
        if not documents:
            raise VectorStoreError("No documents provided")
        
        for i, doc in enumerate(documents):
            if not doc.id:
                raise VectorStoreError(f"Document {i} has empty ID")
            
            self._validate_vector(doc.embedding)
            
            if not doc.content:
                self.logger.warning(f"Document {doc.id} has empty content")


class VectorStoreRegistry:
    """Registry for vector store implementations."""
    
    def __init__(self):
        self._stores: Dict[str, type] = {}
        self._instances: Dict[str, BaseVectorStore] = {}
    
    def register(self, name: str, store_class: type) -> None:
        """Register a vector store class."""
        if not issubclass(store_class, BaseVectorStore):
            raise ValueError("Store class must inherit from BaseVectorStore")
        
        self._stores[name] = store_class
        logger.info(f"Registered vector store: {name}")
    
    def get_store_class(self, name: str) -> Optional[type]:
        """Get vector store class by name."""
        return self._stores.get(name)
    
    def create_store(self, name: str, config: VectorStoreConfig) -> BaseVectorStore:
        """Create vector store instance."""
        store_class = self.get_store_class(name)
        if not store_class:
            available = list(self._stores.keys())
            raise VectorStoreError(f"Unknown vector store '{name}'. Available: {available}")
        
        # Check cache
        cache_key = f"{name}_{config.collection_name}_{hash(str(config.__dict__))}"
        if cache_key in self._instances:
            return self._instances[cache_key]
        
        # Create new instance
        instance = store_class(config)
        self._instances[cache_key] = instance
        
        return instance
    
    def list_stores(self) -> List[str]:
        """List all registered store names."""
        return list(self._stores.keys())


# Global registry instance
vector_store_registry = VectorStoreRegistry()