"""Base classes and interfaces for embedding providers."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from app.observability.logging import get_logger
from app.observability.metrics import RAGMetrics
from app.observability.tracing import trace_function

logger = get_logger("ragstack.embeddings")


@dataclass
class EmbeddingResult:
    """Result from embedding operation."""
    embeddings: List[List[float]]
    model: str
    dimensions: int
    total_tokens: int
    texts_processed: int
    metadata: Dict[str, Any]


@dataclass
class EmbeddingConfig:
    """Configuration for embedding providers."""
    model: str
    batch_size: int = 100
    max_retries: int = 3
    timeout: float = 30.0
    rate_limit_rpm: Optional[int] = None
    dimensions: Optional[int] = None
    normalize: bool = True


class EmbeddingError(Exception):
    """Base exception for embedding operations."""
    pass


class EmbeddingRateLimitError(EmbeddingError):
    """Rate limit exceeded."""
    pass


class EmbeddingModelError(EmbeddingError):
    """Model-specific error."""
    pass


class BaseEmbeddingProvider(ABC):
    """Abstract base class for embedding providers."""
    
    def __init__(self, config: EmbeddingConfig):
        self.config = config
        self.logger = logger
        self._model_info: Optional[Dict[str, Any]] = None
    
    @abstractmethod
    async def embed_texts(self, texts: List[str]) -> EmbeddingResult:
        """
        Generate embeddings for a list of texts.
        
        Args:
            texts: List of text strings to embed
            
        Returns:
            EmbeddingResult with embeddings and metadata
            
        Raises:
            EmbeddingError: On embedding generation failure
        """
        pass
    
    @abstractmethod
    async def embed_query(self, query: str) -> List[float]:
        """
        Generate embedding for a single query.
        
        Args:
            query: Query text to embed
            
        Returns:
            Query embedding vector
            
        Raises:
            EmbeddingError: On embedding generation failure
        """
        pass
    
    @abstractmethod
    def get_dimensions(self) -> int:
        """
        Get the dimensionality of embeddings produced by this provider.
        
        Returns:
            Number of dimensions in embeddings
        """
        pass
    
    @abstractmethod
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the embedding model.
        
        Returns:
            Dictionary with model information
        """
        pass
    
    def supports_batch_processing(self) -> bool:
        """Whether this provider supports batch processing."""
        return True
    
    def get_max_batch_size(self) -> int:
        """Get maximum recommended batch size."""
        return self.config.batch_size
    
    def estimate_tokens(self, text: str) -> int:
        """
        Estimate token count for text.
        Default implementation uses character-based approximation.
        
        Args:
            text: Input text
            
        Returns:
            Estimated token count
        """
        # Rough approximation: ~4 characters per token for English
        return max(1, len(text) // 4)
    
    def estimate_cost(self, total_tokens: int) -> float:
        """
        Estimate cost for embedding operation.
        Default implementation returns 0.0 (free/local models).
        
        Args:
            total_tokens: Total number of tokens
            
        Returns:
            Estimated cost in USD
        """
        return 0.0
    
    @trace_function("batch_embed_texts", "embedding")
    async def batch_embed_texts(
        self, 
        texts: List[str],
        show_progress: bool = False
    ) -> EmbeddingResult:
        """
        Embed texts with automatic batching.
        
        Args:
            texts: List of texts to embed
            show_progress: Whether to show progress
            
        Returns:
            Combined embedding result
        """
        if not texts:
            return EmbeddingResult(
                embeddings=[],
                model=self.config.model,
                dimensions=self.get_dimensions(),
                total_tokens=0,
                texts_processed=0,
                metadata={"batches": 0}
            )
        
        max_batch_size = self.get_max_batch_size()
        batches = [
            texts[i:i + max_batch_size] 
            for i in range(0, len(texts), max_batch_size)
        ]
        
        all_embeddings = []
        total_tokens = 0
        batch_count = 0
        
        for i, batch in enumerate(batches):
            if show_progress and len(batches) > 1:
                self.logger.info(f"Processing batch {i+1}/{len(batches)} ({len(batch)} texts)")
            
            try:
                result = await self.embed_texts(batch)
                all_embeddings.extend(result.embeddings)
                total_tokens += result.total_tokens
                batch_count += 1
                
                # Track metrics
                RAGMetrics.track_embedding(
                    provider=self.__class__.__name__,
                    token_count=result.total_tokens,
                    duration=0.0,  # Individual batch timing handled in implementation
                    success=True
                )
                
            except Exception as e:
                self.logger.error(f"Batch {i+1} failed: {e}")
                
                # Track failed metrics
                RAGMetrics.track_embedding(
                    provider=self.__class__.__name__,
                    token_count=0,
                    duration=0.0,
                    success=False
                )
                raise
        
        return EmbeddingResult(
            embeddings=all_embeddings,
            model=self.config.model,
            dimensions=self.get_dimensions(),
            total_tokens=total_tokens,
            texts_processed=len(texts),
            metadata={
                "batches": batch_count,
                "batch_size": max_batch_size,
                "provider": self.__class__.__name__
            }
        )
    
    def _validate_texts(self, texts: List[str]) -> List[str]:
        """
        Validate and clean input texts.
        
        Args:
            texts: Input texts
            
        Returns:
            Cleaned texts
            
        Raises:
            EmbeddingError: If texts are invalid
        """
        if not texts:
            raise EmbeddingError("No texts provided for embedding")
        
        cleaned_texts = []
        for i, text in enumerate(texts):
            if not isinstance(text, str):
                raise EmbeddingError(f"Text at index {i} is not a string: {type(text)}")
            
            # Clean and validate
            cleaned_text = text.strip()
            if not cleaned_text:
                # Replace empty texts with placeholder
                cleaned_text = " "
                self.logger.warning(f"Empty text at index {i}, using placeholder")
            
            cleaned_texts.append(cleaned_text)
        
        return cleaned_texts
    
    def _validate_embedding_result(
        self, 
        embeddings: List[List[float]], 
        expected_count: int
    ) -> None:
        """
        Validate embedding results.
        
        Args:
            embeddings: Generated embeddings
            expected_count: Expected number of embeddings
            
        Raises:
            EmbeddingError: If embeddings are invalid
        """
        if len(embeddings) != expected_count:
            raise EmbeddingError(
                f"Expected {expected_count} embeddings, got {len(embeddings)}"
            )
        
        expected_dims = self.get_dimensions()
        for i, embedding in enumerate(embeddings):
            if not isinstance(embedding, list):
                raise EmbeddingError(f"Embedding {i} is not a list: {type(embedding)}")
            
            if len(embedding) != expected_dims:
                raise EmbeddingError(
                    f"Embedding {i} has {len(embedding)} dimensions, expected {expected_dims}"
                )
            
            # Check for NaN or infinite values
            for j, val in enumerate(embedding):
                if not isinstance(val, (int, float)):
                    raise EmbeddingError(f"Embedding {i}[{j}] is not numeric: {type(val)}")
                
                if not (-1e6 < val < 1e6):  # Reasonable bounds check
                    raise EmbeddingError(f"Embedding {i}[{j}] has extreme value: {val}")


class EmbeddingRegistry:
    """Registry for embedding providers."""
    
    def __init__(self):
        self._providers: Dict[str, type] = {}
        self._instances: Dict[str, BaseEmbeddingProvider] = {}
    
    def register(self, name: str, provider_class: type) -> None:
        """Register an embedding provider class."""
        if not issubclass(provider_class, BaseEmbeddingProvider):
            raise ValueError(f"Provider class must inherit from BaseEmbeddingProvider")
        
        self._providers[name] = provider_class
        logger.info(f"Registered embedding provider: {name}")
    
    def get_provider_class(self, name: str) -> Optional[type]:
        """Get provider class by name."""
        return self._providers.get(name)
    
    def create_provider(
        self, 
        name: str, 
        config: EmbeddingConfig
    ) -> BaseEmbeddingProvider:
        """Create provider instance with configuration."""
        provider_class = self.get_provider_class(name)
        if not provider_class:
            available = list(self._providers.keys())
            raise EmbeddingError(f"Unknown provider '{name}'. Available: {available}")
        
        # Check if we have a cached instance with same config
        cache_key = f"{name}_{hash(str(config.__dict__))}"
        if cache_key in self._instances:
            return self._instances[cache_key]
        
        # Create new instance
        instance = provider_class(config)
        self._instances[cache_key] = instance
        
        return instance
    
    def list_providers(self) -> List[str]:
        """List all registered provider names."""
        return list(self._providers.keys())


# Global registry instance
embedding_registry = EmbeddingRegistry()