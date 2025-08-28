"""Base classes for document chunking strategies."""

import hashlib
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

from app.config.settings import ChunkerType
from app.ingest.loaders.base import Document
from app.observability.logging import get_logger
from app.observability.tracing import trace_function

logger = get_logger("ragstack.chunkers")


@dataclass
class Chunk:
    """Represents a chunk of text with metadata."""
    
    content: str
    source: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self):
        """Add computed metadata after initialization."""
        if "chunk_id" not in self.metadata:
            self.metadata["chunk_id"] = self._generate_chunk_id()
        
        if "chunk_length" not in self.metadata:
            self.metadata["chunk_length"] = len(self.content)
        
        if "created_at" not in self.metadata:
            self.metadata["created_at"] = datetime.utcnow().isoformat()
    
    def _generate_chunk_id(self) -> str:
        """Generate unique chunk ID based on content and source."""
        content_for_id = f"{self.source}:{self.content[:100]}"
        return hashlib.sha256(content_for_id.encode("utf-8")).hexdigest()[:16]


@dataclass
class ChunkingConfig:
    """Configuration for chunking strategies."""
    
    chunk_size: int = 1000
    chunk_overlap: int = 200
    min_chunk_size: int = 100
    max_chunk_size: int = 2000
    
    # For sentence-based chunking
    sentence_window_size: int = 3
    sentence_overlap: int = 1
    
    # For semantic chunking
    semantic_threshold: float = 0.75
    use_sentence_boundaries: bool = True
    
    # For section-aware chunking
    respect_sections: bool = True
    section_headers: List[str] = field(default_factory=lambda: [
        "# ", "## ", "### ", "#### ", "##### ", "###### ",  # Markdown headers
        "<h1", "<h2", "<h3", "<h4", "<h5", "<h6",  # HTML headers
    ])
    
    # For auto-merge chunking
    target_chunk_size: int = 800
    merge_threshold: float = 0.5


class BaseChunker(ABC):
    """Abstract base class for document chunkers."""
    
    def __init__(self, config: Optional[ChunkingConfig] = None):
        self.config = config or ChunkingConfig()
        self.logger = logger
    
    @abstractmethod
    def chunk(self, document: Document) -> List[Chunk]:
        """Chunk a document into smaller pieces."""
        pass
    
    def _create_chunk(
        self, 
        content: str, 
        document: Document, 
        chunk_index: int,
        additional_metadata: Optional[Dict[str, Any]] = None
    ) -> Chunk:
        """Create a chunk with standard metadata."""
        metadata = document.metadata.copy()
        metadata.update({
            "parent_source": document.source,
            "chunk_index": chunk_index,
            "chunker_type": self.__class__.__name__,
            "chunk_size_config": self.config.chunk_size,
            "chunk_overlap_config": self.config.chunk_overlap,
        })
        
        if additional_metadata:
            metadata.update(additional_metadata)
        
        return Chunk(
            content=content.strip(),
            source=f"{document.source}#chunk-{chunk_index}",
            metadata=metadata
        )
    
    def _should_merge_chunks(self, chunk1: Chunk, chunk2: Chunk) -> bool:
        """Determine if two chunks should be merged."""
        total_length = len(chunk1.content) + len(chunk2.content)
        return total_length <= self.config.max_chunk_size
    
    def _merge_chunks(self, chunks: List[Chunk]) -> List[Chunk]:
        """Merge small adjacent chunks if possible."""
        if not chunks:
            return chunks
        
        merged = []
        current_chunk = chunks[0]
        
        for next_chunk in chunks[1:]:
            if (
                len(current_chunk.content) < self.config.min_chunk_size * 2
                and self._should_merge_chunks(current_chunk, next_chunk)
            ):
                # Merge chunks
                merged_content = current_chunk.content + "\\n\\n" + next_chunk.content
                merged_metadata = current_chunk.metadata.copy()
                merged_metadata["merged_with"] = next_chunk.metadata.get("chunk_id")
                merged_metadata["chunk_length"] = len(merged_content)
                
                current_chunk = Chunk(
                    content=merged_content,
                    source=current_chunk.source,
                    metadata=merged_metadata
                )
            else:
                merged.append(current_chunk)
                current_chunk = next_chunk
        
        merged.append(current_chunk)
        return merged


class ChunkerRegistry:
    """Registry for chunking strategies."""
    
    def __init__(self):
        self._chunkers: Dict[ChunkerType, BaseChunker] = {}
    
    def register(self, chunker_type: ChunkerType, chunker: BaseChunker) -> None:
        """Register a chunker."""
        self._chunkers[chunker_type] = chunker
        logger.info(f"Registered chunker: {chunker_type.value}")
    
    def get_chunker(self, chunker_type: ChunkerType) -> Optional[BaseChunker]:
        """Get chunker by type."""
        return self._chunkers.get(chunker_type)
    
    @trace_function("chunk_documents", "chunking")
    def chunk_documents(
        self, 
        documents: List[Document], 
        chunker_type: ChunkerType
    ) -> List[Chunk]:
        """Chunk a list of documents using the specified strategy."""
        chunker = self.get_chunker(chunker_type)
        if not chunker:
            logger.error(f"No chunker found for type: {chunker_type}")
            return []
        
        logger.info(f"Chunking {len(documents)} documents with {chunker_type.value}")
        
        all_chunks = []
        for doc in documents:
            try:
                chunks = chunker.chunk(doc)
                all_chunks.extend(chunks)
                logger.debug(f"Chunked {doc.source} into {len(chunks)} chunks")
            except Exception as e:
                logger.error(f"Error chunking document {doc.source}: {e}")
                continue
        
        logger.info(f"Generated {len(all_chunks)} chunks total")
        return all_chunks


# Global chunker registry
chunker_registry = ChunkerRegistry()