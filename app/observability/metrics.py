"""Metrics collection and tracking for RAGStack."""

import time
from contextlib import contextmanager
from typing import Any, Dict, Generator, Optional

from app.config.settings import settings
from app.observability.logging import get_logger

logger = get_logger("ragstack.metrics")


class MetricsCollector:
    """In-memory metrics collector with optional external integrations."""

    def __init__(self):
        self.counters: Dict[str, int] = {}
        self.histograms: Dict[str, list] = {}
        self.gauges: Dict[str, float] = {}

    def increment(self, name: str, value: int = 1, tags: Optional[Dict[str, Any]] = None) -> None:
        """Increment a counter metric."""
        key = self._make_key(name, tags)
        self.counters[key] = self.counters.get(key, 0) + value
        logger.debug(f"Counter incremented: {key} = {self.counters[key]}")

    def histogram(self, name: str, value: float, tags: Optional[Dict[str, Any]] = None) -> None:
        """Record a histogram value."""
        key = self._make_key(name, tags)
        if key not in self.histograms:
            self.histograms[key] = []
        self.histograms[key].append(value)
        logger.debug(f"Histogram recorded: {key} = {value}")

    def gauge(self, name: str, value: float, tags: Optional[Dict[str, Any]] = None) -> None:
        """Set a gauge value."""
        key = self._make_key(name, tags)
        self.gauges[key] = value
        logger.debug(f"Gauge set: {key} = {value}")

    @contextmanager
    def timer(self, name: str, tags: Optional[Dict[str, Any]] = None) -> Generator[None, None, None]:
        """Context manager for timing operations."""
        start_time = time.time()
        try:
            yield
        finally:
            duration = time.time() - start_time
            self.histogram(f"{name}.duration", duration, tags)

    def _make_key(self, name: str, tags: Optional[Dict[str, Any]]) -> str:
        """Make a key from metric name and tags."""
        if not tags:
            return name
        tag_str = ",".join(f"{k}={v}" for k, v in sorted(tags.items()))
        return f"{name}[{tag_str}]"

    def get_summary(self) -> Dict[str, Any]:
        """Get a summary of all metrics."""
        return {
            "counters": dict(self.counters),
            "histograms": {
                k: {
                    "count": len(v),
                    "sum": sum(v),
                    "avg": sum(v) / len(v) if v else 0,
                    "min": min(v) if v else 0,
                    "max": max(v) if v else 0,
                }
                for k, v in self.histograms.items()
            },
            "gauges": dict(self.gauges),
        }

    def reset(self) -> None:
        """Reset all metrics."""
        self.counters.clear()
        self.histograms.clear()
        self.gauges.clear()


# Global metrics collector
metrics = MetricsCollector()


class RAGMetrics:
    """RAG-specific metrics tracking."""

    @staticmethod
    def track_request(endpoint: str, status_code: int, duration: float) -> None:
        """Track API request metrics."""
        metrics.increment("requests.total", tags={"endpoint": endpoint, "status": status_code})
        metrics.histogram("requests.duration", duration, tags={"endpoint": endpoint})

    @staticmethod
    def track_ingestion(
        source_type: str,
        document_count: int,
        chunk_count: int,
        duration: float,
        success: bool = True,
    ) -> None:
        """Track document ingestion metrics."""
        status = "success" if success else "error"
        metrics.increment("ingestion.documents", document_count, tags={"source_type": source_type, "status": status})
        metrics.increment("ingestion.chunks", chunk_count, tags={"source_type": source_type, "status": status})
        metrics.histogram("ingestion.duration", duration, tags={"source_type": source_type})

    @staticmethod
    def track_embedding(
        provider: str,
        token_count: int,
        duration: float,
        success: bool = True,
    ) -> None:
        """Track embedding generation metrics."""
        status = "success" if success else "error"
        metrics.increment("embeddings.requests", tags={"provider": provider, "status": status})
        metrics.increment("embeddings.tokens", token_count, tags={"provider": provider})
        metrics.histogram("embeddings.duration", duration, tags={"provider": provider})

    @staticmethod
    def track_retrieval(
        vector_store: str,
        query_type: str,
        result_count: int,
        duration: float,
        cache_hit: bool = False,
    ) -> None:
        """Track retrieval metrics."""
        cache_status = "hit" if cache_hit else "miss"
        metrics.increment("retrieval.queries", tags={"vector_store": vector_store, "type": query_type})
        metrics.increment("retrieval.results", result_count, tags={"vector_store": vector_store, "type": query_type})
        metrics.histogram("retrieval.duration", duration, tags={"vector_store": vector_store, "type": query_type})
        metrics.increment("retrieval.cache", tags={"status": cache_status})

    @staticmethod
    def track_reranking(
        reranker: str,
        input_count: int,
        output_count: int,
        duration: float,
        success: bool = True,
    ) -> None:
        """Track reranking metrics."""
        status = "success" if success else "error"
        metrics.increment("reranking.requests", tags={"reranker": reranker, "status": status})
        metrics.gauge("reranking.input_count", input_count, tags={"reranker": reranker})
        metrics.gauge("reranking.output_count", output_count, tags={"reranker": reranker})
        metrics.histogram("reranking.duration", duration, tags={"reranker": reranker})

    @staticmethod
    def track_generation(
        provider: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        duration: float,
        success: bool = True,
    ) -> None:
        """Track LLM generation metrics."""
        status = "success" if success else "error"
        metrics.increment("generation.requests", tags={"provider": provider, "model": model, "status": status})
        metrics.increment("generation.input_tokens", input_tokens, tags={"provider": provider, "model": model})
        metrics.increment("generation.output_tokens", output_tokens, tags={"provider": provider, "model": model})
        metrics.histogram("generation.duration", duration, tags={"provider": provider, "model": model})

    @staticmethod
    def track_cache_operation(cache_type: str, operation: str, hit: bool = False) -> None:
        """Track cache operations."""
        status = "hit" if hit else "miss"
        metrics.increment("cache.operations", tags={"type": cache_type, "operation": operation, "status": status})


# Convenience functions
def track_request_duration(endpoint: str):
    """Decorator to track request duration."""
    return metrics.timer(f"request.{endpoint}")


def track_operation_duration(operation: str, tags: Optional[Dict[str, Any]] = None):
    """Decorator to track operation duration."""
    return metrics.timer(f"operation.{operation}", tags)