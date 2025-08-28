"""PostgreSQL + pgvector adapter implementation."""

import json
import time
from typing import Any, Dict, List, Optional

import asyncpg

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


class PostgresVectorStore(BaseVectorStore):
    """PostgreSQL + pgvector implementation."""
    
    def __init__(self, config: Optional[VectorStoreConfig] = None):
        if config is None:
            config = VectorStoreConfig(
                collection_name=settings.postgres.table_name,
                distance_metric=DistanceMetric.COSINE,
                connection_params={
                    "host": settings.postgres.host,
                    "port": settings.postgres.port,
                    "database": settings.postgres.database,
                    "user": settings.postgres.username,
                    "password": settings.postgres.password,
                }
            )
        
        super().__init__(config)
        
        self.pool = None
        self.table_name = config.collection_name
        
        # Distance function mapping
        self._distance_operators = {
            DistanceMetric.COSINE: "<=>",  # pgvector cosine distance
            DistanceMetric.EUCLIDEAN: "<->",  # pgvector L2 distance  
            DistanceMetric.DOT_PRODUCT: "<#>",  # pgvector inner product (negative)
        }
        
        # Index types
        self._index_types = {
            "hnsw": "hnsw",
            "ivfflat": "ivfflat",
        }
    
    async def initialize(self) -> None:
        """Initialize PostgreSQL connection pool and setup tables."""
        try:
            # Create connection pool
            connection_params = self.config.connection_params
            
            self.pool = await asyncpg.create_pool(
                host=connection_params["host"],
                port=connection_params["port"],
                database=connection_params["database"],
                user=connection_params["user"],
                password=connection_params["password"],
                min_size=1,
                max_size=20,
            )
            
            self.logger.info(f"Created PostgreSQL connection pool")
            
            # Setup database schema
            await self._setup_schema()
            
            self._is_initialized = True
            
        except Exception as e:
            raise VectorStoreError(f"Failed to initialize PostgreSQL: {e}")
    
    async def close(self) -> None:
        """Close PostgreSQL connection pool."""
        if self.pool:
            await self.pool.close()
            self.pool = None
        
        self._is_initialized = False
        self.logger.info("PostgreSQL connection pool closed")
    
    async def _setup_schema(self) -> None:
        """Setup database schema and indexes."""
        async with self.pool.acquire() as conn:
            # Enable pgvector extension
            await conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            
            # Create documents table if it doesn't exist
            create_table_sql = f"""
            CREATE TABLE IF NOT EXISTS {self.table_name} (
                id TEXT PRIMARY KEY,
                content TEXT NOT NULL,
                embedding vector({self.config.dimensions or 1536}),
                metadata JSONB DEFAULT '{{}}',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
            await conn.execute(create_table_sql)
            
            # Create indexes for better performance
            index_type = self.config.index_type or "hnsw"
            distance_op = self._distance_operators[self.config.distance_metric]
            
            # Vector similarity index
            vector_index_sql = f"""
            CREATE INDEX IF NOT EXISTS {self.table_name}_embedding_{index_type}_idx 
            ON {self.table_name} 
            USING {index_type} (embedding {distance_op})
            """
            
            # Handle index creation (might fail if dimensions don't match)
            try:
                await conn.execute(vector_index_sql)
                self.logger.info(f"Created {index_type} index on embeddings")
            except Exception as e:
                self.logger.warning(f"Failed to create vector index: {e}")
            
            # Metadata index for filtering
            await conn.execute(f"CREATE INDEX IF NOT EXISTS {self.table_name}_metadata_gin_idx ON {self.table_name} USING gin (metadata)")
            
            # Updated timestamp trigger
            trigger_sql = f"""
            CREATE OR REPLACE FUNCTION update_updated_at_column()
            RETURNS TRIGGER AS $$
            BEGIN
                NEW.updated_at = CURRENT_TIMESTAMP;
                RETURN NEW;
            END;
            $$ language 'plpgsql';
            
            DROP TRIGGER IF EXISTS update_{self.table_name}_updated_at ON {self.table_name};
            CREATE TRIGGER update_{self.table_name}_updated_at 
                BEFORE UPDATE ON {self.table_name} 
                FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();
            """
            await conn.execute(trigger_sql)
            
            self.logger.info(f"Database schema setup complete for table: {self.table_name}")
    
    @trace_function("postgres_upsert", "vector_store")
    async def upsert(self, documents: List[VectorDocument]) -> None:
        """Insert or update documents in PostgreSQL."""
        if not self._is_initialized:
            await self.initialize()
        
        self._validate_documents(documents)
        
        if not documents:
            return
        
        async with self.pool.acquire() as conn:
            try:
                # Prepare data for bulk upsert
                values = []
                for doc in documents:
                    values.append((
                        doc.id,
                        doc.content,
                        doc.embedding,
                        json.dumps(doc.metadata)
                    ))
                
                # Use INSERT ... ON CONFLICT for upsert
                upsert_sql = f"""
                INSERT INTO {self.table_name} (id, content, embedding, metadata)
                VALUES ($1, $2, $3, $4::jsonb)
                ON CONFLICT (id) DO UPDATE SET
                    content = EXCLUDED.content,
                    embedding = EXCLUDED.embedding,
                    metadata = EXCLUDED.metadata,
                    updated_at = CURRENT_TIMESTAMP
                """
                
                # Execute in transaction for atomicity
                async with conn.transaction():
                    await conn.executemany(upsert_sql, values)
                
                self.logger.debug(f"Upserted {len(documents)} documents to PostgreSQL")
                
                # Update stats
                self._stats["last_updated"] = time.time()
                
            except Exception as e:
                raise VectorStoreError(f"Failed to upsert documents to PostgreSQL: {e}")
    
    @trace_function("postgres_search", "vector_store")
    async def search(self, query: SearchQuery) -> List[VectorSearchResult]:
        """Perform similarity search in PostgreSQL."""
        if not self._is_initialized:
            await self.initialize()
        
        self._validate_vector(query.vector)
        
        async with self.pool.acquire() as conn:
            try:
                # Build base query
                distance_op = self._distance_operators[self.config.distance_metric]
                
                select_fields = ["id", "metadata"]
                if query.include_content:
                    select_fields.append("content")
                if query.include_embeddings:
                    select_fields.append("embedding")
                
                # Calculate similarity score
                if self.config.distance_metric == DistanceMetric.COSINE:
                    score_expr = f"1 - (embedding {distance_op} $1::vector)"
                elif self.config.distance_metric == DistanceMetric.DOT_PRODUCT:
                    score_expr = f"-(embedding {distance_op} $1::vector)"  # Negate inner product distance
                else:  # Euclidean
                    score_expr = f"1 / (1 + (embedding {distance_op} $1::vector))"
                
                base_sql = f"""
                SELECT {', '.join(select_fields)}, 
                       {score_expr} as score,
                       embedding {distance_op} $1::vector as distance
                FROM {self.table_name}
                """
                
                # Add WHERE clause for filters
                where_conditions = []
                params = [query.vector]
                param_counter = 2
                
                if query.filters:
                    filter_conditions, filter_params = self._build_where_conditions(query.filters, param_counter)
                    where_conditions.extend(filter_conditions)
                    params.extend(filter_params)
                    param_counter += len(filter_params)
                
                # Add minimum score filter
                if query.min_score:
                    where_conditions.append(f"{score_expr} >= ${param_counter}")
                    params.append(query.min_score)
                    param_counter += 1
                
                # Combine WHERE conditions
                if where_conditions:
                    base_sql += " WHERE " + " AND ".join(where_conditions)
                
                # Order and limit
                base_sql += f" ORDER BY embedding {distance_op} $1::vector"
                base_sql += f" LIMIT {query.top_k}"
                
                # Execute query
                rows = await conn.fetch(base_sql, *params)
                
                # Process results
                search_results = []
                for row in rows:
                    result = VectorSearchResult(
                        id=row["id"],
                        score=float(row["score"]),
                        metadata=dict(row["metadata"]) if row["metadata"] else {},
                        content=row.get("content"),
                        embedding=list(row["embedding"]) if query.include_embeddings and "embedding" in row else None,
                    )
                    search_results.append(result)
                
                # Update stats
                self._stats["total_queries"] += 1
                
                self.logger.debug(f"PostgreSQL search returned {len(search_results)} results")
                
                return search_results
                
            except Exception as e:
                raise VectorStoreError(f"Failed to search PostgreSQL: {e}")
    
    async def delete(self, ids: List[str]) -> int:
        """Delete documents from PostgreSQL."""
        if not self._is_initialized:
            await self.initialize()
        
        if not ids:
            return 0
        
        async with self.pool.acquire() as conn:
            try:
                # Delete documents
                delete_sql = f"DELETE FROM {self.table_name} WHERE id = ANY($1)"
                result = await conn.execute(delete_sql, ids)
                
                # Extract number of deleted rows from result
                deleted_count = int(result.split()[-1]) if result.startswith("DELETE") else 0
                
                self.logger.debug(f"Deleted {deleted_count} documents from PostgreSQL")
                
                return deleted_count
                
            except Exception as e:
                raise VectorStoreError(f"Failed to delete documents from PostgreSQL: {e}")
    
    async def get_by_ids(self, ids: List[str]) -> List[Optional[VectorDocument]]:
        """Retrieve documents by IDs from PostgreSQL."""
        if not self._is_initialized:
            await self.initialize()
        
        if not ids:
            return []
        
        async with self.pool.acquire() as conn:
            try:
                # Fetch documents
                select_sql = f"""
                SELECT id, content, embedding, metadata
                FROM {self.table_name}
                WHERE id = ANY($1)
                """
                
                rows = await conn.fetch(select_sql, ids)
                
                # Create mapping from ID to document
                id_to_doc = {}
                for row in rows:
                    doc = VectorDocument(
                        id=row["id"],
                        content=row["content"],
                        embedding=list(row["embedding"]),
                        metadata=dict(row["metadata"]) if row["metadata"] else {}
                    )
                    id_to_doc[row["id"]] = doc
                
                # Return documents in requested order
                result_documents = []
                for requested_id in ids:
                    result_documents.append(id_to_doc.get(requested_id))
                
                return result_documents
                
            except Exception as e:
                raise VectorStoreError(f"Failed to retrieve documents from PostgreSQL: {e}")
    
    async def count(self, filters: Optional[List[SearchFilter]] = None) -> int:
        """Count documents in PostgreSQL table."""
        if not self._is_initialized:
            await self.initialize()
        
        async with self.pool.acquire() as conn:
            try:
                base_sql = f"SELECT COUNT(*) FROM {self.table_name}"
                params = []
                
                if filters:
                    where_conditions, filter_params = self._build_where_conditions(filters, 1)
                    if where_conditions:
                        base_sql += " WHERE " + " AND ".join(where_conditions)
                        params.extend(filter_params)
                
                count = await conn.fetchval(base_sql, *params)
                return int(count)
                
            except Exception as e:
                raise VectorStoreError(f"Failed to count documents in PostgreSQL: {e}")
    
    def _build_where_conditions(self, filters: List[SearchFilter], param_start: int) -> tuple:
        """Build WHERE conditions and parameters for PostgreSQL query."""
        conditions = []
        params = []
        param_counter = param_start
        
        for filter_item in filters:
            field = filter_item.field
            operator = filter_item.operator
            value = filter_item.value
            
            # Use JSONB operators for metadata fields
            field_expr = f"metadata->>'{field}'"
            
            if operator == "eq":
                conditions.append(f"{field_expr} = ${param_counter}")
                params.append(str(value))
            elif operator == "ne":
                conditions.append(f"{field_expr} != ${param_counter}")
                params.append(str(value))
            elif operator == "in":
                placeholders = ",".join([f"${param_counter + i}" for i in range(len(value))])
                conditions.append(f"{field_expr} IN ({placeholders})")
                params.extend([str(v) for v in value])
                param_counter += len(value) - 1
            elif operator == "not_in":
                placeholders = ",".join([f"${param_counter + i}" for i in range(len(value))])
                conditions.append(f"{field_expr} NOT IN ({placeholders})")
                params.extend([str(v) for v in value])
                param_counter += len(value) - 1
            elif operator in ["gt", "gte", "lt", "lte"]:
                # Try to handle numeric comparisons
                op_map = {"gt": ">", "gte": ">=", "lt": "<", "lte": "<="}
                sql_op = op_map[operator]
                
                # Try numeric comparison first, fallback to text
                conditions.append(f"CASE WHEN {field_expr} ~ '^-?[0-9]+\\.?[0-9]*$' THEN {field_expr}::float {sql_op} ${param_counter} ELSE FALSE END")
                params.append(float(value))
            elif operator == "contains":
                conditions.append(f"{field_expr} ILIKE ${param_counter}")
                params.append(f"%{value}%")
            else:
                self.logger.warning(f"Unsupported operator '{operator}' in PostgreSQL, skipping filter")
                continue
            
            param_counter += 1
        
        return conditions, params
    
    async def create_index(self, index_type: str = "hnsw") -> None:
        """Create or recreate vector similarity index."""
        if not self._is_initialized:
            await self.initialize()
        
        async with self.pool.acquire() as conn:
            try:
                distance_op = self._distance_operators[self.config.distance_metric]
                
                # Drop existing index if it exists
                drop_sql = f"DROP INDEX IF EXISTS {self.table_name}_embedding_{index_type}_idx"
                await conn.execute(drop_sql)
                
                # Create new index
                create_sql = f"""
                CREATE INDEX {self.table_name}_embedding_{index_type}_idx 
                ON {self.table_name} 
                USING {index_type} (embedding {distance_op})
                """
                
                await conn.execute(create_sql)
                self.logger.info(f"Created {index_type} index on {self.table_name}")
                
            except Exception as e:
                raise VectorStoreError(f"Failed to create index: {e}")


def create_postgres_store(
    table_name: Optional[str] = None,
    distance_metric: DistanceMetric = DistanceMetric.COSINE,
    dimensions: Optional[int] = None,
    **kwargs
) -> PostgresVectorStore:
    """Create PostgreSQL vector store with configuration."""
    config = VectorStoreConfig(
        collection_name=table_name or settings.postgres.table_name,
        distance_metric=distance_metric,
        dimensions=dimensions,
        connection_params={
            "host": settings.postgres.host,
            "port": settings.postgres.port,
            "database": settings.postgres.database,
            "user": settings.postgres.username,
            "password": settings.postgres.password,
            **kwargs
        }
    )
    return PostgresVectorStore(config)


# Register in the global registry
from app.index.vector_stores.base import vector_store_registry
vector_store_registry.register("postgres", PostgresVectorStore)
vector_store_registry.register("pgvector", PostgresVectorStore)