"""ChromaDB vector store adapter implementation."""

import time
import uuid
from typing import Any, Dict, List, Optional

from app.config.settings import settings
from app.index.vector_stores.base import (
    BaseVectorStore,
    DistanceMetric,
    SearchFilter,
    SearchQuery,
    VectorDocument,
    VectorSearchResult,
    VectorStoreConfig,
    VectorStoreError,
)
from app.observability.tracing import trace_function


class ChromaVectorStore(BaseVectorStore):
    """ChromaDB vector store implementation."""
    
    def __init__(self, config: Optional[VectorStoreConfig] = None):
        if config is None:
            config = VectorStoreConfig(
                collection_name=settings.chroma.collection_name,
                distance_metric=DistanceMetric.COSINE,
                connection_params={
                    "persist_directory": settings.chroma.persist_directory,
                    "host": getattr(settings.chroma, "host", None),
                    "port": getattr(settings.chroma, "port", None),
                }
            )
        
        super().__init__(config)
        
        self.client = None
        self.collection = None
        self._distance_map = {
            DistanceMetric.COSINE: "cosine",
            DistanceMetric.EUCLIDEAN: "l2", 
            DistanceMetric.DOT_PRODUCT: "ip",
        }
    
    async def initialize(self) -> None:
        """Initialize ChromaDB client and collection."""
        try:
            import chromadb
            from chromadb.config import Settings
            
            # Create client
            connection_params = self.config.connection_params
            persist_directory = connection_params.get("persist_directory")
            host = connection_params.get("host")
            port = connection_params.get("port")
            
            if host and port:
                # Remote ChromaDB server
                self.client = chromadb.HttpClient(host=host, port=port)
                self.logger.info(f"Connected to ChromaDB server at {host}:{port}")
            else:
                # Local persistent ChromaDB
                chroma_settings = Settings()
                if persist_directory:
                    chroma_settings.persist_directory = persist_directory
                    chroma_settings.is_persistent = True
                
                self.client = chromadb.Client(chroma_settings)
                self.logger.info(f"Initialized local ChromaDB at {persist_directory}")
            
            # Get or create collection
            distance_function = self._distance_map.get(
                self.config.distance_metric, 
                "cosine"
            )
            
            try:
                # Try to get existing collection
                self.collection = self.client.get_collection(
                    name=self.config.collection_name
                )
                self.logger.info(f"Using existing collection: {self.config.collection_name}")
                
                # Validate distance function matches
                collection_metadata = self.collection.metadata or {}
                existing_distance = collection_metadata.get("hnsw:space", "cosine")
                if existing_distance != distance_function:
                    self.logger.warning(
                        f"Collection distance function mismatch: "
                        f"expected {distance_function}, found {existing_distance}"
                    )
            
            except Exception:
                # Create new collection
                metadata = {"hnsw:space": distance_function}
                
                self.collection = self.client.create_collection(
                    name=self.config.collection_name,
                    metadata=metadata
                )
                self.logger.info(f"Created new collection: {self.config.collection_name}")
            
            self._is_initialized = True
            
        except ImportError:
            raise VectorStoreError(
                "chromadb is required for Chroma vector store. "
                "Install with: pip install chromadb"
            )
        except Exception as e:
            raise VectorStoreError(f"Failed to initialize ChromaDB: {e}")
    
    async def close(self) -> None:
        """Close ChromaDB connections."""
        # ChromaDB doesn't require explicit cleanup
        self.client = None
        self.collection = None
        self._is_initialized = False
        self.logger.info("ChromaDB connection closed")
    
    @trace_function("chroma_upsert", "vector_store")
    async def upsert(self, documents: List[VectorDocument]) -> None:
        """Insert or update documents in ChromaDB."""
        if not self._is_initialized:
            await self.initialize()
        
        self._validate_documents(documents)
        
        if not documents:
            return
        
        try:
            # Prepare data for ChromaDB
            ids = [doc.id for doc in documents]
            embeddings = [doc.embedding for doc in documents]
            documents_content = [doc.content for doc in documents]
            metadatas = [doc.metadata for doc in documents]
            
            # ChromaDB upsert
            self.collection.upsert(
                ids=ids,
                embeddings=embeddings,
                documents=documents_content,
                metadatas=metadatas
            )
            
            self.logger.debug(f"Upserted {len(documents)} documents to ChromaDB")
            
            # Update stats
            self._stats["last_updated"] = time.time()
            
        except Exception as e:
            raise VectorStoreError(f"Failed to upsert documents to ChromaDB: {e}")
    
    @trace_function("chroma_search", "vector_store")
    async def search(self, query: SearchQuery) -> List[VectorSearchResult]:
        """Perform similarity search in ChromaDB."""
        if not self._is_initialized:
            await self.initialize()
        
        self._validate_vector(query.vector)
        
        try:
            # Prepare ChromaDB query
            chroma_query = {
                "query_embeddings": [query.vector],
                "n_results": query.top_k,
            }
            
            # Add filters if specified
            if query.filters:
                where_clause = self._build_where_clause(query.filters)
                if where_clause:
                    chroma_query["where"] = where_clause
            
            # Include additional data
            include = ["distances", "metadatas"]
            if query.include_content:
                include.append("documents")
            if query.include_embeddings:
                include.append("embeddings")
            
            chroma_query["include"] = include
            
            # Execute search
            results = self.collection.query(**chroma_query)
            
            # Process results
            search_results = []
            
            # ChromaDB returns lists of lists, we want the first query's results
            ids = results.get("ids", [[]])[0]
            distances = results.get("distances", [[]])[0]
            metadatas = results.get("metadatas", [[]])[0]
            documents = results.get("documents", [[]])[0] if query.include_content else [None] * len(ids)
            embeddings = results.get("embeddings", [[]])[0] if query.include_embeddings else [None] * len(ids)
            
            for i, doc_id in enumerate(ids):
                distance = distances[i] if i < len(distances) else 1.0
                
                # Convert distance to similarity score
                # ChromaDB returns distances, we want similarity scores (higher = better)
                if self.config.distance_metric == DistanceMetric.COSINE:
                    score = 1.0 - distance  # Cosine distance to similarity
                elif self.config.distance_metric == DistanceMetric.EUCLIDEAN:
                    score = 1.0 / (1.0 + distance)  # Convert to similarity
                else:
                    score = 1.0 - min(distance, 1.0)  # General conversion
                
                # Apply minimum score filter
                if query.min_score and score < query.min_score:
                    continue
                
                result = VectorSearchResult(
                    id=doc_id,
                    score=score,
                    metadata=metadatas[i] if i < len(metadatas) else {},
                    content=documents[i] if documents[i] is not None else None,
                    embedding=embeddings[i] if embeddings[i] is not None else None,
                )
                
                search_results.append(result)
            
            # Update stats
            self._stats["total_queries"] += 1
            
            self.logger.debug(f"ChromaDB search returned {len(search_results)} results")
            
            return search_results
            
        except Exception as e:
            raise VectorStoreError(f"Failed to search ChromaDB: {e}")
    
    async def delete(self, ids: List[str]) -> int:
        """Delete documents from ChromaDB."""
        if not self._is_initialized:
            await self.initialize()
        
        if not ids:
            return 0
        
        try:
            # Check which IDs exist
            existing_results = self.collection.get(ids=ids, include=[])
            existing_ids = set(existing_results.get("ids", []))
            
            # Delete existing IDs
            ids_to_delete = [id for id in ids if id in existing_ids]
            
            if ids_to_delete:
                self.collection.delete(ids=ids_to_delete)
                self.logger.debug(f"Deleted {len(ids_to_delete)} documents from ChromaDB")
            
            return len(ids_to_delete)
            
        except Exception as e:
            raise VectorStoreError(f"Failed to delete documents from ChromaDB: {e}")
    
    async def get_by_ids(self, ids: List[str]) -> List[Optional[VectorDocument]]:
        """Retrieve documents by IDs from ChromaDB."""
        if not self._is_initialized:
            await self.initialize()
        
        if not ids:
            return []
        
        try:
            results = self.collection.get(
                ids=ids,
                include=["documents", "metadatas", "embeddings"]
            )
            
            # Create mapping from ID to result data
            result_ids = results.get("ids", [])
            documents = results.get("documents", [])
            metadatas = results.get("metadatas", [])
            embeddings = results.get("embeddings", [])
            
            id_to_data = {}
            for i, result_id in enumerate(result_ids):
                id_to_data[result_id] = {
                    "content": documents[i] if i < len(documents) else "",
                    "metadata": metadatas[i] if i < len(metadatas) else {},
                    "embedding": embeddings[i] if i < len(embeddings) else [],
                }
            
            # Build result list in requested order
            result_documents = []
            for requested_id in ids:
                if requested_id in id_to_data:
                    data = id_to_data[requested_id]
                    doc = VectorDocument(
                        id=requested_id,
                        content=data["content"],
                        embedding=data["embedding"],
                        metadata=data["metadata"]
                    )
                    result_documents.append(doc)
                else:
                    result_documents.append(None)
            
            return result_documents
            
        except Exception as e:
            raise VectorStoreError(f"Failed to retrieve documents from ChromaDB: {e}")
    
    async def count(self, filters: Optional[List[SearchFilter]] = None) -> int:
        """Count documents in ChromaDB collection."""
        if not self._is_initialized:
            await self.initialize()
        
        try:
            # Build where clause if filters provided
            where_clause = None
            if filters:
                where_clause = self._build_where_clause(filters)
            
            # Get count
            if where_clause:
                results = self.collection.get(where=where_clause, include=[])
                count = len(results.get("ids", []))
            else:
                count = self.collection.count()
            
            return count
            
        except Exception as e:
            raise VectorStoreError(f"Failed to count documents in ChromaDB: {e}")
    
    def _build_where_clause(self, filters: List[SearchFilter]) -> Optional[Dict[str, Any]]:
        """Build ChromaDB where clause from filters."""
        if not filters:
            return None
        
        # ChromaDB supports simple where clauses
        where_clause = {}
        
        for filter_item in filters:
            field = filter_item.field
            operator = filter_item.operator
            value = filter_item.value
            
            # Map operators to ChromaDB syntax
            if operator == "eq":
                where_clause[field] = value
            elif operator == "ne":
                where_clause[field] = {"$ne": value}
            elif operator == "in":
                where_clause[field] = {"$in": value}
            elif operator == "not_in":
                where_clause[field] = {"$nin": value}
            elif operator == "gt":
                where_clause[field] = {"$gt": value}
            elif operator == "gte":
                where_clause[field] = {"$gte": value}
            elif operator == "lt":
                where_clause[field] = {"$lt": value}
            elif operator == "lte":
                where_clause[field] = {"$lte": value}
            elif operator == "contains":
                # ChromaDB doesn't support contains, skip
                self.logger.warning(f"Contains operator not supported in ChromaDB, skipping filter: {field}")
                continue
            else:
                self.logger.warning(f"Unsupported operator '{operator}' in ChromaDB, skipping filter")
                continue
        
        return where_clause if where_clause else None


def create_chroma_store(
    collection_name: Optional[str] = None,
    persist_directory: Optional[str] = None,
    distance_metric: DistanceMetric = DistanceMetric.COSINE,
    **kwargs
) -> ChromaVectorStore:
    """Create ChromaDB vector store with configuration."""
    config = VectorStoreConfig(
        collection_name=collection_name or settings.chroma.collection_name,
        distance_metric=distance_metric,
        connection_params={
            "persist_directory": persist_directory or settings.chroma.persist_directory,
            **kwargs
        }
    )
    return ChromaVectorStore(config)


# Register in the global registry
from app.index.vector_stores.base import vector_store_registry
vector_store_registry.register("chroma", ChromaVectorStore)