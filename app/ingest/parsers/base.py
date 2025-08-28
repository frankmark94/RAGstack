"""Base classes for document preprocessing."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from app.ingest.loaders.base import Document
from app.observability.logging import get_logger
from app.observability.tracing import trace_function

logger = get_logger("ragstack.parsers")


@dataclass
class PreprocessingConfig:
    """Configuration for document preprocessing."""
    
    # Text normalization
    normalize_whitespace: bool = True
    normalize_quotes: bool = True
    normalize_dashes: bool = True
    fix_encoding: bool = True
    
    # Language detection
    detect_language: bool = True
    min_language_confidence: float = 0.8
    allowed_languages: Optional[List[str]] = None  # e.g., ['en', 'es', 'fr']
    
    # Content filtering
    min_content_length: int = 50
    max_content_length: int = 500000
    remove_boilerplate: bool = True
    remove_navigation: bool = True
    remove_advertisements: bool = True
    
    # Deduplication
    enable_deduplication: bool = True
    similarity_threshold: float = 0.95
    
    # Custom filters
    custom_filters: Dict[str, Any] = field(default_factory=dict)


class BasePreprocessor(ABC):
    """Abstract base class for document preprocessors."""
    
    def __init__(self, config: Optional[PreprocessingConfig] = None):
        self.config = config or PreprocessingConfig()
        self.logger = logger
    
    @abstractmethod
    def process(self, document: Document) -> Optional[Document]:
        """Process a document and return the processed version or None if filtered out."""
        pass
    
    def should_skip(self, document: Document) -> bool:
        """Check if document should be skipped based on basic criteria."""
        content_length = len(document.content.strip())
        
        if content_length < self.config.min_content_length:
            self.logger.debug(f"Skipping document (too short): {document.source}")
            return True
        
        if content_length > self.config.max_content_length:
            self.logger.debug(f"Skipping document (too long): {document.source}")
            return True
        
        return False


class PreprocessingPipeline:
    """Pipeline that applies multiple preprocessors in sequence."""
    
    def __init__(self, config: Optional[PreprocessingConfig] = None):
        self.config = config or PreprocessingConfig()
        self.processors: List[BasePreprocessor] = []
    
    def add_processor(self, processor: BasePreprocessor) -> None:
        """Add a preprocessor to the pipeline."""
        self.processors.append(processor)
        logger.info(f"Added processor: {processor.__class__.__name__}")
    
    @trace_function("preprocess_documents", "preprocessing")
    def process(self, documents: List[Document]) -> List[Document]:
        """Process a list of documents through the pipeline."""
        processed_docs = []
        
        for doc in documents:
            processed_doc = doc
            
            # Apply each processor in sequence
            for processor in self.processors:
                if processed_doc is None:
                    break
                    
                try:
                    processed_doc = processor.process(processed_doc)
                except Exception as e:
                    logger.error(f"Error in processor {processor.__class__.__name__} for {doc.source}: {e}")
                    processed_doc = None
                    break
            
            if processed_doc is not None:
                processed_docs.append(processed_doc)
            else:
                logger.debug(f"Document filtered out: {doc.source}")
        
        logger.info(f"Preprocessing complete: {len(documents)} -> {len(processed_docs)} documents")
        return processed_docs