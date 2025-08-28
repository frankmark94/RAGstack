"""Structured logging configuration for RAGStack."""

import json
import logging
import sys
import uuid
from contextvars import ContextVar
from datetime import datetime
from typing import Any, Dict, Optional

from app.config.settings import settings

# Context variables for request tracing
request_id_var: ContextVar[Optional[str]] = ContextVar("request_id", default=None)
trace_id_var: ContextVar[Optional[str]] = ContextVar("trace_id", default=None)
user_id_var: ContextVar[Optional[str]] = ContextVar("user_id", default=None)


class StructuredFormatter(logging.Formatter):
    """JSON formatter for structured logging."""

    def format(self, record: logging.LogRecord) -> str:
        """Format log record as JSON."""
        # Base log data
        log_data = {
            "timestamp": datetime.utcnow().isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        # Add context variables if available
        request_id = request_id_var.get()
        if request_id:
            log_data["request_id"] = request_id

        trace_id = trace_id_var.get()
        if trace_id:
            log_data["trace_id"] = trace_id

        user_id = user_id_var.get()
        if user_id:
            log_data["user_id"] = user_id

        # Add extra fields from the log record
        if hasattr(record, "extra_fields"):
            log_data.update(record.extra_fields)

        # Add exception info if present
        if record.exc_info:
            log_data["exception"] = self.formatException(record.exc_info)

        return json.dumps(log_data)


class RAGLogger:
    """Enhanced logger with structured logging and context tracking."""

    def __init__(self, name: str):
        self.logger = logging.getLogger(name)
        self._setup_logger()

    def _setup_logger(self) -> None:
        """Setup logger with structured formatter."""
        if self.logger.handlers:
            return  # Already configured

        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(StructuredFormatter())
        
        self.logger.addHandler(handler)
        self.logger.setLevel(getattr(logging, settings.observability.log_level.upper()))
        self.logger.propagate = False

    def debug(self, message: str, **kwargs: Any) -> None:
        """Log debug message with extra fields."""
        self._log(logging.DEBUG, message, kwargs)

    def info(self, message: str, **kwargs: Any) -> None:
        """Log info message with extra fields."""
        self._log(logging.INFO, message, kwargs)

    def warning(self, message: str, **kwargs: Any) -> None:
        """Log warning message with extra fields."""
        self._log(logging.WARNING, message, kwargs)

    def error(self, message: str, **kwargs: Any) -> None:
        """Log error message with extra fields."""
        self._log(logging.ERROR, message, kwargs)

    def critical(self, message: str, **kwargs: Any) -> None:
        """Log critical message with extra fields."""
        self._log(logging.CRITICAL, message, kwargs)

    def _log(self, level: int, message: str, extra_fields: Dict[str, Any]) -> None:
        """Internal logging method with extra fields."""
        if extra_fields:
            self.logger.log(level, message, extra={"extra_fields": extra_fields})
        else:
            self.logger.log(level, message)


def get_logger(name: str) -> RAGLogger:
    """Get a configured RAG logger instance."""
    return RAGLogger(name)


def set_request_context(
    request_id: Optional[str] = None,
    trace_id: Optional[str] = None,
    user_id: Optional[str] = None,
) -> str:
    """Set request context for logging."""
    if not request_id:
        request_id = str(uuid.uuid4())
    
    if not trace_id:
        trace_id = str(uuid.uuid4())

    request_id_var.set(request_id)
    trace_id_var.set(trace_id)
    if user_id:
        user_id_var.set(user_id)

    return request_id


def clear_request_context() -> None:
    """Clear request context."""
    request_id_var.set(None)
    trace_id_var.set(None)
    user_id_var.set(None)


# Global logger instances
logger = get_logger("ragstack")
api_logger = get_logger("ragstack.api")
ingest_logger = get_logger("ragstack.ingest")
retrieval_logger = get_logger("ragstack.retrieval")
llm_logger = get_logger("ragstack.llm")