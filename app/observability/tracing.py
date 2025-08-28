"""Distributed tracing for RAGStack with Langfuse integration."""

import functools
import time
from contextlib import contextmanager
from typing import Any, Callable, Dict, Generator, Optional, TypeVar, Union

from app.config.settings import ObservabilityType, settings
from app.observability.logging import get_logger, set_request_context

logger = get_logger("ragstack.tracing")

F = TypeVar("F", bound=Callable[..., Any])


class BaseTracer:
    """Base tracer interface."""

    def trace(self, name: str, **kwargs) -> Any:
        """Create a trace context manager."""
        raise NotImplementedError

    def span(self, name: str, **kwargs) -> Any:
        """Create a span context manager."""
        raise NotImplementedError

    def set_tags(self, **tags: Any) -> None:
        """Set tags on the current span."""
        pass

    def log_event(self, event: str, **data: Any) -> None:
        """Log an event in the current span."""
        pass


class NoOpTracer(BaseTracer):
    """No-operation tracer for when tracing is disabled."""

    @contextmanager
    def trace(self, name: str, **kwargs) -> Generator[None, None, None]:
        """No-op trace context."""
        yield

    @contextmanager
    def span(self, name: str, **kwargs) -> Generator[None, None, None]:
        """No-op span context."""
        yield


class LangfuseTracer(BaseTracer):
    """Langfuse-based tracer."""

    def __init__(self):
        self.client = None
        self._initialize_client()

    def _initialize_client(self) -> None:
        """Initialize Langfuse client if credentials are available."""
        try:
            if (
                settings.observability.langfuse_public_key
                and settings.observability.langfuse_secret_key
            ):
                from langfuse import Langfuse

                self.client = Langfuse(
                    public_key=settings.observability.langfuse_public_key,
                    secret_key=settings.observability.langfuse_secret_key,
                    host=settings.observability.langfuse_host,
                )
                logger.info("Langfuse tracing initialized")
            else:
                logger.warning("Langfuse credentials not provided, tracing disabled")
        except ImportError:
            logger.warning("Langfuse not installed, tracing disabled")

    @contextmanager
    def trace(self, name: str, **kwargs) -> Generator[Any, None, None]:
        """Create a Langfuse trace."""
        if not self.client:
            yield None
            return

        trace = self.client.trace(name=name, **kwargs)
        try:
            yield trace
        finally:
            trace.update(end_time=time.time())

    @contextmanager
    def span(self, name: str, **kwargs) -> Generator[Any, None, None]:
        """Create a Langfuse span."""
        if not self.client:
            yield None
            return

        span = self.client.span(name=name, **kwargs)
        try:
            yield span
        finally:
            span.update(end_time=time.time())


class TracingManager:
    """Manages tracing across the application."""

    def __init__(self):
        self.tracer = self._create_tracer()

    def _create_tracer(self) -> BaseTracer:
        """Create appropriate tracer based on configuration."""
        if not settings.observability.enable_tracing:
            return NoOpTracer()

        if settings.observability_type == ObservabilityType.LANGFUSE:
            return LangfuseTracer()

        # Add other tracer types here (OpenTelemetry, etc.)
        return NoOpTracer()

    @contextmanager
    def trace_request(
        self, 
        name: str, 
        user_id: Optional[str] = None, 
        **metadata: Any
    ) -> Generator[Any, None, None]:
        """Trace a complete request."""
        request_id = set_request_context(user_id=user_id)
        
        with self.tracer.trace(
            name=name,
            user_id=user_id,
            metadata={"request_id": request_id, **metadata},
        ) as trace:
            logger.info(f"Starting request trace: {name}", request_id=request_id)
            try:
                yield trace
            except Exception as e:
                logger.error(f"Request trace failed: {name}", error=str(e), request_id=request_id)
                if trace and hasattr(trace, 'update'):
                    trace.update(status="ERROR", error=str(e))
                raise
            finally:
                logger.info(f"Completed request trace: {name}", request_id=request_id)

    @contextmanager
    def trace_operation(
        self, 
        name: str, 
        operation_type: str = "operation",
        **metadata: Any
    ) -> Generator[Any, None, None]:
        """Trace an operation within a request."""
        with self.tracer.span(
            name=name,
            metadata={"operation_type": operation_type, **metadata},
        ) as span:
            start_time = time.time()
            logger.debug(f"Starting operation: {name}")
            try:
                yield span
            except Exception as e:
                logger.error(f"Operation failed: {name}", error=str(e))
                if span and hasattr(span, 'update'):
                    span.update(status="ERROR", error=str(e))
                raise
            finally:
                duration = time.time() - start_time
                logger.debug(f"Completed operation: {name}", duration=duration)
                if span and hasattr(span, 'update'):
                    span.update(metadata={**metadata, "duration": duration})

    def trace_llm_call(
        self,
        name: str,
        model: str,
        provider: str,
        input_text: str,
        **metadata: Any
    ) -> Any:
        """Trace an LLM call with specific LLM metadata."""
        return self.trace_operation(
            name=name,
            operation_type="llm",
            model=model,
            provider=provider,
            input=input_text,
            **metadata
        )

    def trace_embedding_call(
        self,
        name: str,
        model: str,
        provider: str,
        input_count: int,
        **metadata: Any
    ) -> Any:
        """Trace an embedding call."""
        return self.trace_operation(
            name=name,
            operation_type="embedding",
            model=model,
            provider=provider,
            input_count=input_count,
            **metadata
        )

    def trace_retrieval_call(
        self,
        name: str,
        vector_store: str,
        query_type: str,
        top_k: int,
        **metadata: Any
    ) -> Any:
        """Trace a retrieval call."""
        return self.trace_operation(
            name=name,
            operation_type="retrieval",
            vector_store=vector_store,
            query_type=query_type,
            top_k=top_k,
            **metadata
        )


# Global tracing manager
tracing = TracingManager()


def trace_function(
    name: Optional[str] = None,
    operation_type: str = "function",
    **trace_metadata: Any
) -> Callable[[F], F]:
    """Decorator to trace function calls."""
    def decorator(func: F) -> F:
        @functools.wraps(func)
        async def async_wrapper(*args, **kwargs):
            trace_name = name or f"{func.__module__}.{func.__name__}"
            with tracing.trace_operation(trace_name, operation_type, **trace_metadata):
                return await func(*args, **kwargs)

        @functools.wraps(func)
        def sync_wrapper(*args, **kwargs):
            trace_name = name or f"{func.__module__}.{func.__name__}"
            with tracing.trace_operation(trace_name, operation_type, **trace_metadata):
                return func(*args, **kwargs)

        # Check if function is async
        if hasattr(func, "__code__") and func.__code__.co_flags & 0x80:
            return async_wrapper
        else:
            return sync_wrapper

    return decorator


def trace_llm(
    name: Optional[str] = None,
    model: Optional[str] = None,
    provider: Optional[str] = None,
) -> Callable[[F], F]:
    """Decorator to trace LLM calls."""
    def decorator(func: F) -> F:
        @functools.wraps(func)
        async def async_wrapper(*args, **kwargs):
            trace_name = name or f"llm.{func.__name__}"
            # Try to extract model and provider from args/kwargs if not provided
            actual_model = model or kwargs.get("model") or getattr(args[0] if args else None, "model", "unknown")
            actual_provider = provider or kwargs.get("provider") or getattr(args[0] if args else None, "provider", "unknown")
            
            with tracing.trace_llm_call(
                trace_name,
                actual_model,
                actual_provider,
                str(kwargs.get("input", kwargs.get("messages", ""))),
            ):
                return await func(*args, **kwargs)

        @functools.wraps(func)
        def sync_wrapper(*args, **kwargs):
            trace_name = name or f"llm.{func.__name__}"
            actual_model = model or kwargs.get("model") or getattr(args[0] if args else None, "model", "unknown")
            actual_provider = provider or kwargs.get("provider") or getattr(args[0] if args else None, "provider", "unknown")
            
            with tracing.trace_llm_call(
                trace_name,
                actual_model,
                actual_provider,
                str(kwargs.get("input", kwargs.get("messages", ""))),
            ):
                return func(*args, **kwargs)

        if hasattr(func, "__code__") and func.__code__.co_flags & 0x80:
            return async_wrapper
        else:
            return sync_wrapper

    return decorator