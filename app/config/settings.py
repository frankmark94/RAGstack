"""Configuration settings for RAGStack using Pydantic."""

from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class ModelProvider(str, Enum):
    """Supported LLM providers."""
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    AZURE_OPENAI = "azure_openai"
    VLLM = "vllm"


class EmbeddingsProvider(str, Enum):
    """Supported embedding providers."""
    OPENAI = "openai"
    SBERT = "sbert"
    COHERE = "cohere"
    VOYAGE = "voyage"


class VectorStore(str, Enum):
    """Supported vector stores."""
    OPENSEARCH = "opensearch"
    PGVECTOR = "pgvector"
    QDRANT = "qdrant"
    PINECONE = "pinecone"
    CHROMA = "chroma"


class ChunkerType(str, Enum):
    """Supported chunking strategies."""
    STRATEGIC_RECURSIVE = "strategic_recursive"
    SENTENCE_WINDOW = "sentence_window"
    SEMANTIC = "semantic"
    SECTION_AWARE = "section_aware"
    AUTO_MERGE = "auto_merge"


class RerankerType(str, Enum):
    """Supported reranker types."""
    BGE = "bge"
    COHERE = "cohere"
    OPENAI = "openai"
    NONE = "none"


class CacheType(str, Enum):
    """Supported cache types."""
    REDIS = "redis"
    LOCAL = "local"
    NONE = "none"


class ObservabilityType(str, Enum):
    """Supported observability platforms."""
    LANGFUSE = "langfuse"
    OTEL = "otel"
    NONE = "none"


class OpenAISettings(BaseModel):
    """OpenAI configuration."""
    api_key: Optional[str] = None
    api_base: str = "https://api.openai.com/v1"
    organization_id: Optional[str] = None
    embedding_model: str = "text-embedding-3-large"
    chat_model: str = "gpt-4-turbo-preview"
    temperature: float = 0.1
    max_tokens: int = 4096


class AnthropicSettings(BaseModel):
    """Anthropic configuration."""
    api_key: Optional[str] = None
    model: str = "claude-3-opus-20240229"
    temperature: float = 0.1
    max_tokens: int = 4096


class AzureOpenAISettings(BaseModel):
    """Azure OpenAI configuration."""
    api_key: Optional[str] = None
    endpoint: Optional[str] = None
    api_version: str = "2024-02-01"
    embedding_deployment: Optional[str] = None
    chat_deployment: Optional[str] = None


class VLLMSettings(BaseModel):
    """vLLM configuration."""
    endpoint: str = "http://localhost:8000"
    model: str = "meta-llama/Llama-2-7b-chat-hf"
    temperature: float = 0.1
    max_tokens: int = 4096


class OpenSearchSettings(BaseModel):
    """OpenSearch configuration."""
    host: str = "localhost"
    port: int = 9200
    username: Optional[str] = None
    password: Optional[str] = None
    use_ssl: bool = False
    verify_certs: bool = False
    index_name: str = "ragstack"


class PostgresSettings(BaseModel):
    """PostgreSQL + pgvector configuration."""
    host: str = "localhost"
    port: int = 5432
    database: str = "ragstack"
    username: str = "postgres"
    password: Optional[str] = None
    table_name: str = "documents"


class QdrantSettings(BaseModel):
    """Qdrant configuration."""
    host: str = "localhost"
    port: int = 6333
    api_key: Optional[str] = None
    collection_name: str = "ragstack"
    use_grpc: bool = False


class PineconeSettings(BaseModel):
    """Pinecone configuration."""
    api_key: Optional[str] = None
    environment: str = "us-west1-gcp-free"
    index_name: str = "ragstack"


class ChromaSettings(BaseModel):
    """Chroma configuration."""
    host: str = "localhost"
    port: int = 8000
    collection_name: str = "ragstack"
    persist_directory: Optional[str] = "./chroma_db"


class CohereSettings(BaseModel):
    """Cohere configuration."""
    api_key: Optional[str] = None
    embedding_model: str = "embed-english-v3.0"
    rerank_model: str = "rerank-english-v2.0"


class VoyageSettings(BaseModel):
    """Voyage configuration."""
    api_key: Optional[str] = None
    model: str = "voyage-large-2"


class RedisSettings(BaseModel):
    """Redis configuration."""
    host: str = "localhost"
    port: int = 6379
    password: Optional[str] = None
    db: int = 0
    ttl: int = 3600  # 1 hour


class ChunkingSettings(BaseModel):
    """Chunking configuration."""
    chunk_size: int = 1000
    chunk_overlap: int = 200
    min_chunk_size: int = 100
    max_chunk_size: int = 2000
    sentence_window_size: int = 3
    semantic_threshold: float = 0.75


class RetrievalSettings(BaseModel):
    """Retrieval configuration."""
    top_k: int = 10
    rerank_top_k: int = 5
    max_context_tokens: int = 4000
    use_hybrid: bool = True
    use_multi_query: bool = True
    use_hyde: bool = False
    multi_query_count: int = 4
    fusion_weights: Dict[str, float] = {"dense": 0.7, "sparse": 0.3}


class SecuritySettings(BaseModel):
    """Security configuration."""
    enable_pii_detection: bool = True
    enable_prompt_injection_detection: bool = True
    allowed_domains: List[str] = []
    api_key_header: str = "X-API-Key"
    api_keys: List[str] = []


class ObservabilitySettings(BaseModel):
    """Observability configuration."""
    langfuse_public_key: Optional[str] = None
    langfuse_secret_key: Optional[str] = None
    langfuse_host: str = "https://cloud.langfuse.com"
    otel_endpoint: Optional[str] = None
    log_level: str = "INFO"
    enable_tracing: bool = True


class Settings(BaseSettings):
    """Main settings class."""
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        env_nested_delimiter="__",
    )

    # Core settings
    app_name: str = "RAGStack"
    app_version: str = "0.1.0"
    debug: bool = False
    environment: str = "development"
    
    # API settings
    host: str = "0.0.0.0"
    port: int = 8000
    reload: bool = False
    
    # Provider selections
    model_provider: ModelProvider = ModelProvider.OPENAI
    embeddings_provider: EmbeddingsProvider = EmbeddingsProvider.OPENAI
    vector_store: VectorStore = VectorStore.CHROMA
    chunker_type: ChunkerType = ChunkerType.STRATEGIC_RECURSIVE
    reranker_type: RerankerType = RerankerType.NONE
    cache_type: CacheType = CacheType.LOCAL
    observability_type: ObservabilityType = ObservabilityType.NONE
    
    # Provider-specific settings
    openai: OpenAISettings = Field(default_factory=OpenAISettings)
    anthropic: AnthropicSettings = Field(default_factory=AnthropicSettings)
    azure_openai: AzureOpenAISettings = Field(default_factory=AzureOpenAISettings)
    vllm: VLLMSettings = Field(default_factory=VLLMSettings)
    
    opensearch: OpenSearchSettings = Field(default_factory=OpenSearchSettings)
    postgres: PostgresSettings = Field(default_factory=PostgresSettings)
    qdrant: QdrantSettings = Field(default_factory=QdrantSettings)
    pinecone: PineconeSettings = Field(default_factory=PineconeSettings)
    chroma: ChromaSettings = Field(default_factory=ChromaSettings)
    
    cohere: CohereSettings = Field(default_factory=CohereSettings)
    voyage: VoyageSettings = Field(default_factory=VoyageSettings)
    
    redis: RedisSettings = Field(default_factory=RedisSettings)
    
    # Feature settings
    chunking: ChunkingSettings = Field(default_factory=ChunkingSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    security: SecuritySettings = Field(default_factory=SecuritySettings)
    observability: ObservabilitySettings = Field(default_factory=ObservabilitySettings)
    
    # Data paths
    data_dir: Path = Path("./data")
    cache_dir: Path = Path("./cache")
    
    @validator("data_dir", "cache_dir", pre=True)
    def ensure_path(cls, v):
        """Ensure paths are Path objects."""
        return Path(v) if not isinstance(v, Path) else v

    def __init__(self, **kwargs):
        """Initialize settings and create directories."""
        super().__init__(**kwargs)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)


# Global settings instance
settings = Settings()