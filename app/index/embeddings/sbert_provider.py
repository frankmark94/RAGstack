"""SentenceTransformers local embedding provider implementation."""

import time
from typing import Any, Dict, List, Optional

from app.index.embeddings.base import (
    BaseEmbeddingProvider,
    EmbeddingConfig,
    EmbeddingError,
    EmbeddingResult,
)
from app.observability.tracing import trace_function

# Popular SentenceTransformers models with their specifications
SBERT_MODELS = {
    "all-MiniLM-L6-v2": {
        "dimensions": 384,
        "max_seq_length": 256,
        "size_mb": 90,
        "speed": "fast",
        "quality": "good"
    },
    "all-MiniLM-L12-v2": {
        "dimensions": 384,
        "max_seq_length": 256,
        "size_mb": 120,
        "speed": "medium",
        "quality": "good"
    },
    "all-mpnet-base-v2": {
        "dimensions": 768,
        "max_seq_length": 384,
        "size_mb": 420,
        "speed": "medium",
        "quality": "excellent"
    },
    "all-distilroberta-v1": {
        "dimensions": 768,
        "max_seq_length": 512,
        "size_mb": 290,
        "speed": "fast",
        "quality": "good"
    },
    "paraphrase-mpnet-base-v2": {
        "dimensions": 768,
        "max_seq_length": 384,
        "size_mb": 420,
        "speed": "medium",
        "quality": "excellent"
    },
    "sentence-transformers/all-MiniLM-L6-v2": {
        "dimensions": 384,
        "max_seq_length": 256,
        "size_mb": 90,
        "speed": "fast",
        "quality": "good"
    }
}


class SentenceTransformersProvider(BaseEmbeddingProvider):
    """SentenceTransformers local embedding provider."""
    
    def __init__(self, config: Optional[EmbeddingConfig] = None):
        if config is None:
            config = EmbeddingConfig(
                model="all-MiniLM-L6-v2",
                batch_size=32,  # Smaller batches for local processing
                normalize=True,
            )
        
        super().__init__(config)
        
        # Initialize model
        self.model = None
        self._model_info = None
        self._device = None
        self._init_model()
    
    def _init_model(self):
        """Initialize the SentenceTransformers model."""
        try:
            from sentence_transformers import SentenceTransformer
            import torch
            
            # Determine device
            if torch.cuda.is_available():
                self._device = "cuda"
                self.logger.info("CUDA available, using GPU for embeddings")
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                self._device = "mps"
                self.logger.info("MPS available, using Apple Silicon GPU")
            else:
                self._device = "cpu"
                self.logger.info("Using CPU for embeddings")
            
            # Load model
            self.logger.info(f"Loading SentenceTransformer model: {self.config.model}")
            start_time = time.time()
            
            self.model = SentenceTransformer(self.config.model, device=self._device)
            
            load_time = time.time() - start_time
            self.logger.info(f"Model loaded in {load_time:.2f}s")
            
            # Get model info
            self._model_info = self._extract_model_info()
            
        except ImportError:
            raise EmbeddingError(
                "sentence-transformers is required for local embeddings. "
                "Install with: pip install sentence-transformers"
            )
        except Exception as e:
            raise EmbeddingError(f"Failed to load SentenceTransformer model: {e}")
    
    def _extract_model_info(self) -> Dict[str, Any]:
        """Extract information about the loaded model."""
        info = {
            "provider": "sentence-transformers",
            "model": self.config.model,
            "device": self._device,
        }
        
        # Get dimensions from model
        if hasattr(self.model, 'get_sentence_embedding_dimension'):
            info["dimensions"] = self.model.get_sentence_embedding_dimension()
        else:
            # Fallback: encode a test sentence
            test_embedding = self.model.encode(["test"], show_progress_bar=False)
            info["dimensions"] = len(test_embedding[0])
        
        # Get max sequence length
        if hasattr(self.model, 'max_seq_length'):
            info["max_seq_length"] = self.model.max_seq_length
        
        # Add model specifications if available
        model_key = self.config.model
        if model_key in SBERT_MODELS:
            info.update(SBERT_MODELS[model_key])
        elif any(key in self.config.model for key in SBERT_MODELS.keys()):
            # Try to find partial match
            for key, specs in SBERT_MODELS.items():
                if key in self.config.model:
                    info.update(specs)
                    break
        
        return info
    
    def get_dimensions(self) -> int:
        """Get embedding dimensions."""
        if self._model_info:
            return self._model_info["dimensions"]
        
        # Fallback: test encoding
        if self.model:
            test_embedding = self.model.encode(["test"], show_progress_bar=False)
            return len(test_embedding[0])
        
        # Last resort: use config or model specs
        model_key = self.config.model
        if model_key in SBERT_MODELS:
            return SBERT_MODELS[model_key]["dimensions"]
        
        raise EmbeddingError("Cannot determine embedding dimensions")
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information."""
        return self._model_info or {"provider": "sentence-transformers", "model": self.config.model}
    
    def get_max_batch_size(self) -> int:
        """Get maximum batch size based on available memory."""
        # Conservative batch sizes based on device
        if self._device == "cuda":
            return min(self.config.batch_size, 64)
        elif self._device == "mps":
            return min(self.config.batch_size, 32)
        else:
            return min(self.config.batch_size, 16)
    
    def estimate_tokens(self, text: str) -> int:
        """
        Estimate tokens for SentenceTransformers.
        Uses word-based approximation since most models use wordpiece tokenization.
        """
        # Rough approximation: ~1.3 tokens per word for BERT-style models
        word_count = len(text.split())
        return max(1, int(word_count * 1.3))
    
    @trace_function("sbert_embed_texts", "embedding")
    async def embed_texts(self, texts: List[str]) -> EmbeddingResult:
        """Generate embeddings using SentenceTransformers."""
        if not self.model:
            raise EmbeddingError("SentenceTransformer model not initialized")
        
        # Validate texts
        clean_texts = self._validate_texts(texts)
        
        # Check batch size
        max_batch_size = self.get_max_batch_size()
        if len(clean_texts) > max_batch_size:
            raise EmbeddingError(f"Batch size {len(clean_texts)} exceeds maximum {max_batch_size}")
        
        # Estimate tokens
        total_tokens = sum(self.estimate_tokens(text) for text in clean_texts)
        
        start_time = time.time()
        
        try:
            # Generate embeddings
            self.logger.debug(f"Generating {len(clean_texts)} embeddings using {self.config.model}")
            
            embeddings = self.model.encode(
                clean_texts,
                batch_size=len(clean_texts),  # Process all at once since we've validated size
                show_progress_bar=len(clean_texts) > 10,  # Show progress for larger batches
                normalize_embeddings=self.config.normalize,
                convert_to_numpy=True,
            )
            
            # Convert to list of lists
            embeddings_list = [embedding.tolist() for embedding in embeddings]
            
            duration = time.time() - start_time
            
            # Validate results
            self._validate_embedding_result(embeddings_list, len(clean_texts))
            
            self.logger.info(
                f"Generated {len(embeddings_list)} embeddings using {self.config.model} "
                f"({total_tokens} tokens, {duration:.2f}s, {len(clean_texts)/duration:.1f} texts/s)"
            )
            
            return EmbeddingResult(
                embeddings=embeddings_list,
                model=self.config.model,
                dimensions=len(embeddings_list[0]) if embeddings_list else self.get_dimensions(),
                total_tokens=total_tokens,
                texts_processed=len(clean_texts),
                metadata={
                    "provider": "sentence-transformers",
                    "device": self._device,
                    "duration": duration,
                    "texts_per_second": len(clean_texts) / duration if duration > 0 else 0,
                    "normalized": self.config.normalize,
                }
            )
            
        except Exception as e:
            raise EmbeddingError(f"Failed to generate embeddings: {e}")
    
    async def embed_query(self, query: str) -> List[float]:
        """Generate embedding for a single query."""
        result = await self.embed_texts([query])
        return result.embeddings[0]
    
    def supports_batch_processing(self) -> bool:
        """SentenceTransformers supports efficient batch processing."""
        return True
    
    def get_memory_usage(self) -> Dict[str, Any]:
        """Get memory usage information (if available)."""
        memory_info = {"device": self._device}
        
        try:
            if self._device == "cuda":
                import torch
                memory_info.update({
                    "gpu_allocated": torch.cuda.memory_allocated(),
                    "gpu_cached": torch.cuda.memory_reserved(),
                    "gpu_max_allocated": torch.cuda.max_memory_allocated(),
                })
            elif self._device == "mps":
                import torch
                memory_info["mps_allocated"] = torch.mps.current_allocated_memory()
        except:
            pass
        
        return memory_info


def create_sbert_provider(
    model: str = "all-MiniLM-L6-v2",
    batch_size: int = 32,
    normalize: bool = True,
    **kwargs
) -> SentenceTransformersProvider:
    """Create SentenceTransformers provider with configuration."""
    config = EmbeddingConfig(
        model=model,
        batch_size=batch_size,
        normalize=normalize,
        **kwargs
    )
    return SentenceTransformersProvider(config)


# Popular model shortcuts
def create_fast_provider(**kwargs) -> SentenceTransformersProvider:
    """Create fast, lightweight embedding provider."""
    return create_sbert_provider(model="all-MiniLM-L6-v2", batch_size=64, **kwargs)


def create_quality_provider(**kwargs) -> SentenceTransformersProvider:
    """Create high-quality embedding provider."""
    return create_sbert_provider(model="all-mpnet-base-v2", batch_size=32, **kwargs)


# Register provider in the global registry
from app.index.embeddings.base import embedding_registry
embedding_registry.register("sentence-transformers", SentenceTransformersProvider)
embedding_registry.register("sbert", SentenceTransformersProvider)  # Alias