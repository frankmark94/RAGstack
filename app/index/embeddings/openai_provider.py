"""OpenAI embedding provider implementation."""

import asyncio
import time
from typing import Any, Dict, List, Optional

import httpx

from app.config.settings import settings
from app.index.embeddings.base import (
    BaseEmbeddingProvider,
    EmbeddingConfig,
    EmbeddingError,
    EmbeddingRateLimitError,
    EmbeddingResult,
)
from app.observability.tracing import trace_function

# Model information for supported OpenAI embedding models
OPENAI_MODELS = {
    "text-embedding-3-large": {
        "dimensions": 3072,
        "max_input_tokens": 8191,
        "price_per_1k_tokens": 0.00013
    },
    "text-embedding-3-small": {
        "dimensions": 1536,
        "max_input_tokens": 8191,
        "price_per_1k_tokens": 0.00002
    },
    "text-embedding-ada-002": {
        "dimensions": 1536,
        "max_input_tokens": 8191,
        "price_per_1k_tokens": 0.0001
    }
}


class OpenAIEmbeddingProvider(BaseEmbeddingProvider):
    """OpenAI embedding provider with async HTTP client."""
    
    def __init__(self, config: Optional[EmbeddingConfig] = None):
        if config is None:
            config = EmbeddingConfig(
                model=settings.openai.embedding_model,
                batch_size=100,  # OpenAI supports up to 2048 inputs per request
                max_retries=3,
                timeout=60.0,
                rate_limit_rpm=500,  # Conservative default
            )
        
        super().__init__(config)
        
        # Validate model
        if self.config.model not in OPENAI_MODELS:
            available = list(OPENAI_MODELS.keys())
            raise EmbeddingError(f"Unsupported model '{self.config.model}'. Available: {available}")
        
        self.model_info = OPENAI_MODELS[self.config.model]
        
        # Initialize HTTP client
        self.client = httpx.AsyncClient(
            timeout=httpx.Timeout(self.config.timeout),
            headers={
                "Authorization": f"Bearer {settings.openai.api_key}",
                "Content-Type": "application/json",
            },
            base_url=settings.openai.api_base,
        )
        
        # Rate limiting
        self._last_request_time = 0.0
        self._request_count = 0
        self._rate_limit_window_start = time.time()
        
        self.logger.info(f"Initialized OpenAI embedding provider: {self.config.model}")
    
    async def __aenter__(self):
        """Async context manager entry."""
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        await self.client.aclose()
    
    async def close(self):
        """Close HTTP client."""
        await self.client.aclose()
    
    def get_dimensions(self) -> int:
        """Get embedding dimensions for the configured model."""
        return self.model_info["dimensions"]
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information."""
        return {
            "provider": "openai",
            "model": self.config.model,
            "dimensions": self.model_info["dimensions"],
            "max_input_tokens": self.model_info["max_input_tokens"],
            "price_per_1k_tokens": self.model_info["price_per_1k_tokens"],
        }
    
    def get_max_batch_size(self) -> int:
        """OpenAI supports up to 2048 inputs per request."""
        return min(self.config.batch_size, 2048)
    
    def estimate_tokens(self, text: str) -> int:
        """Estimate tokens using tiktoken if available, fallback to character count."""
        try:
            import tiktoken
            
            # Get encoding for the model
            if self.config.model.startswith("text-embedding-3"):
                encoding_name = "cl100k_base"  # GPT-4 encoding
            else:
                encoding_name = "cl100k_base"  # Default
            
            encoding = tiktoken.get_encoding(encoding_name)
            return len(encoding.encode(text))
            
        except ImportError:
            # Fallback to character-based estimation
            return super().estimate_tokens(text)
    
    def estimate_cost(self, total_tokens: int) -> float:
        """Estimate cost based on OpenAI pricing."""
        price_per_token = self.model_info["price_per_1k_tokens"] / 1000
        return total_tokens * price_per_token
    
    async def _rate_limit_check(self):
        """Check and enforce rate limits."""
        if not self.config.rate_limit_rpm:
            return
        
        current_time = time.time()
        
        # Reset window if needed (1 minute windows)
        if current_time - self._rate_limit_window_start >= 60:
            self._request_count = 0
            self._rate_limit_window_start = current_time
        
        # Check if we're approaching rate limit
        if self._request_count >= self.config.rate_limit_rpm:
            sleep_time = 60 - (current_time - self._rate_limit_window_start)
            if sleep_time > 0:
                self.logger.warning(f"Rate limit reached, sleeping {sleep_time:.1f}s")
                await asyncio.sleep(sleep_time)
                self._request_count = 0
                self._rate_limit_window_start = time.time()
        
        self._request_count += 1
        self._last_request_time = current_time
    
    @trace_function("openai_embed_texts", "embedding")
    async def embed_texts(self, texts: List[str]) -> EmbeddingResult:
        """Generate embeddings for multiple texts using OpenAI API."""
        if not settings.openai.api_key:
            raise EmbeddingError("OpenAI API key not configured")
        
        # Validate and clean texts
        clean_texts = self._validate_texts(texts)
        
        # Check batch size
        if len(clean_texts) > self.get_max_batch_size():
            raise EmbeddingError(f"Batch size {len(clean_texts)} exceeds maximum {self.get_max_batch_size()}")
        
        # Estimate tokens and cost
        total_tokens = sum(self.estimate_tokens(text) for text in clean_texts)
        estimated_cost = self.estimate_cost(total_tokens)
        
        # Check token limits
        max_tokens = self.model_info["max_input_tokens"]
        for i, text in enumerate(clean_texts):
            text_tokens = self.estimate_tokens(text)
            if text_tokens > max_tokens:
                raise EmbeddingError(f"Text {i} has {text_tokens} tokens, exceeds limit of {max_tokens}")
        
        # Rate limiting
        await self._rate_limit_check()
        
        # Prepare request
        request_data = {
            "input": clean_texts,
            "model": self.config.model,
        }
        
        # Add dimensions parameter for text-embedding-3 models
        if self.config.model.startswith("text-embedding-3") and self.config.dimensions:
            request_data["dimensions"] = self.config.dimensions
        
        start_time = time.time()
        
        # Make request with retries
        for attempt in range(self.config.max_retries):
            try:
                self.logger.debug(f"OpenAI embedding request (attempt {attempt + 1}): {len(clean_texts)} texts")
                
                response = await self.client.post(
                    "/embeddings",
                    json=request_data
                )
                
                if response.status_code == 429:
                    # Rate limited
                    retry_after = int(response.headers.get("retry-after", 60))
                    if attempt < self.config.max_retries - 1:
                        self.logger.warning(f"Rate limited, retrying in {retry_after}s")
                        await asyncio.sleep(retry_after)
                        continue
                    else:
                        raise EmbeddingRateLimitError("Rate limit exceeded, max retries reached")
                
                response.raise_for_status()
                result_data = response.json()
                break
                
            except httpx.HTTPStatusError as e:
                if e.response.status_code == 429:
                    raise EmbeddingRateLimitError(f"Rate limit exceeded: {e}")
                elif e.response.status_code >= 500:
                    # Server error, retry
                    if attempt < self.config.max_retries - 1:
                        wait_time = 2 ** attempt  # Exponential backoff
                        self.logger.warning(f"Server error, retrying in {wait_time}s: {e}")
                        await asyncio.sleep(wait_time)
                        continue
                    else:
                        raise EmbeddingError(f"Server error after {self.config.max_retries} retries: {e}")
                else:
                    # Client error, don't retry
                    error_detail = ""
                    try:
                        error_data = e.response.json()
                        error_detail = error_data.get("error", {}).get("message", "")
                    except:
                        pass
                    raise EmbeddingError(f"OpenAI API error: {e} {error_detail}")
                    
            except (httpx.ConnectError, httpx.TimeoutException) as e:
                if attempt < self.config.max_retries - 1:
                    wait_time = 2 ** attempt
                    self.logger.warning(f"Connection error, retrying in {wait_time}s: {e}")
                    await asyncio.sleep(wait_time)
                    continue
                else:
                    raise EmbeddingError(f"Connection error after {self.config.max_retries} retries: {e}")
        
        duration = time.time() - start_time
        
        # Parse response
        try:
            embeddings_data = result_data.get("data", [])
            if not embeddings_data:
                raise EmbeddingError("No embeddings returned from OpenAI API")
            
            # Sort by index to ensure correct order
            embeddings_data.sort(key=lambda x: x.get("index", 0))
            
            embeddings = [item["embedding"] for item in embeddings_data]
            
            # Get usage information
            usage = result_data.get("usage", {})
            actual_tokens = usage.get("total_tokens", total_tokens)
            
            # Validate results
            self._validate_embedding_result(embeddings, len(clean_texts))
            
            self.logger.info(
                f"Generated {len(embeddings)} embeddings using {self.config.model} "
                f"({actual_tokens} tokens, ${estimated_cost:.6f}, {duration:.2f}s)"
            )
            
            return EmbeddingResult(
                embeddings=embeddings,
                model=self.config.model,
                dimensions=len(embeddings[0]) if embeddings else self.get_dimensions(),
                total_tokens=actual_tokens,
                texts_processed=len(clean_texts),
                metadata={
                    "provider": "openai",
                    "duration": duration,
                    "estimated_cost": estimated_cost,
                    "actual_cost": self.estimate_cost(actual_tokens),
                    "requests": 1,
                    "retries": attempt,
                }
            )
            
        except (KeyError, IndexError, TypeError) as e:
            raise EmbeddingError(f"Failed to parse OpenAI API response: {e}")
    
    async def embed_query(self, query: str) -> List[float]:
        """Generate embedding for a single query."""
        result = await self.embed_texts([query])
        return result.embeddings[0]


def create_openai_provider(
    model: Optional[str] = None,
    batch_size: int = 100,
    **kwargs
) -> OpenAIEmbeddingProvider:
    """Create OpenAI embedding provider with configuration."""
    config = EmbeddingConfig(
        model=model or settings.openai.embedding_model,
        batch_size=batch_size,
        **kwargs
    )
    return OpenAIEmbeddingProvider(config)


# Register provider in the global registry
from app.index.embeddings.base import embedding_registry
embedding_registry.register("openai", OpenAIEmbeddingProvider)