"""Base classes and interfaces for document loaders."""

import hashlib
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Union

from app.observability.logging import get_logger
from app.observability.tracing import trace_function

logger = get_logger("ragstack.loaders")


@dataclass
class Document:
    """Represents a loaded document with metadata."""
    
    content: str
    source: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self):
        """Add computed metadata after initialization."""
        if "content_hash" not in self.metadata:
            self.metadata["content_hash"] = hashlib.sha256(
                self.content.encode("utf-8")
            ).hexdigest()
        
        if "loaded_at" not in self.metadata:
            self.metadata["loaded_at"] = datetime.utcnow().isoformat()
        
        if "content_length" not in self.metadata:
            self.metadata["content_length"] = len(self.content)


@dataclass 
class LoaderConfig:
    """Configuration for document loaders."""
    
    max_file_size: int = 10 * 1024 * 1024  # 10MB default
    encoding: str = "utf-8"
    extract_metadata: bool = True
    skip_empty: bool = True
    allowed_extensions: Optional[List[str]] = None


class BaseLoader(ABC):
    """Abstract base class for document loaders."""
    
    def __init__(self, config: Optional[LoaderConfig] = None):
        self.config = config or LoaderConfig()
        self.logger = logger
    
    @abstractmethod
    def load(self, source: Union[str, Path]) -> Iterator[Document]:
        """Load documents from a source."""
        pass
    
    @abstractmethod
    def can_load(self, source: Union[str, Path]) -> bool:
        """Check if this loader can handle the given source."""
        pass
    
    def _check_file_size(self, file_path: Path) -> bool:
        """Check if file size is within limits."""
        try:
            size = file_path.stat().st_size
            if size > self.config.max_file_size:
                self.logger.warning(
                    f"File too large: {file_path} ({size} bytes > {self.config.max_file_size})"
                )
                return False
            return True
        except OSError as e:
            self.logger.error(f"Error checking file size for {file_path}: {e}")
            return False
    
    def _extract_basic_metadata(self, file_path: Path) -> Dict[str, Any]:
        """Extract basic file metadata."""
        try:
            stat = file_path.stat()
            return {
                "file_path": str(file_path),
                "file_name": file_path.name,
                "file_extension": file_path.suffix.lower(),
                "file_size": stat.st_size,
                "modified_time": datetime.fromtimestamp(stat.st_mtime).isoformat(),
                "created_time": datetime.fromtimestamp(stat.st_ctime).isoformat(),
            }
        except OSError as e:
            self.logger.error(f"Error extracting metadata for {file_path}: {e}")
            return {"file_path": str(file_path), "error": str(e)}


class LoaderRegistry:
    """Registry for document loaders."""
    
    def __init__(self):
        self._loaders: List[BaseLoader] = []
    
    def register(self, loader: BaseLoader) -> None:
        """Register a loader."""
        self._loaders.append(loader)
        logger.info(f"Registered loader: {loader.__class__.__name__}")
    
    def get_loader(self, source: Union[str, Path]) -> Optional[BaseLoader]:
        """Get the appropriate loader for a source."""
        for loader in self._loaders:
            if loader.can_load(source):
                return loader
        return None
    
    @trace_function("load_documents", "ingestion")
    def load_documents(self, source: Union[str, Path]) -> Iterator[Document]:
        """Load documents using the appropriate loader."""
        loader = self.get_loader(source)
        if not loader:
            logger.error(f"No loader found for source: {source}")
            return
        
        logger.info(f"Loading documents from {source} using {loader.__class__.__name__}")
        
        try:
            yield from loader.load(source)
        except Exception as e:
            logger.error(f"Error loading documents from {source}: {e}")
            raise


# Global loader registry
loader_registry = LoaderRegistry()