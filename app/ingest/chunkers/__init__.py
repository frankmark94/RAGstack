"""Document chunking strategies for RAGStack."""

from app.config.settings import ChunkerType
from app.ingest.chunkers.auto_merge import AutoMergeChunker, SmartAutoMergeChunker
from app.ingest.chunkers.base import BaseChunker, Chunk, ChunkingConfig, chunker_registry
from app.ingest.chunkers.recursive import RecursiveTokenChunker, StrategicRecursiveChunker
from app.ingest.chunkers.section_aware import SectionAwareChunker
from app.ingest.chunkers.semantic import SemanticChunker
from app.ingest.chunkers.sentence_window import SentenceWindowChunker, AdaptiveSentenceWindowChunker

# Register all chunkers
chunker_registry.register(ChunkerType.STRATEGIC_RECURSIVE, StrategicRecursiveChunker())
chunker_registry.register(ChunkerType.SENTENCE_WINDOW, SentenceWindowChunker())
chunker_registry.register(ChunkerType.SEMANTIC, SemanticChunker())
chunker_registry.register(ChunkerType.SECTION_AWARE, SectionAwareChunker())
chunker_registry.register(ChunkerType.AUTO_MERGE, AutoMergeChunker())

__all__ = [
    "BaseChunker",
    "Chunk", 
    "ChunkingConfig",
    "chunker_registry",
    "RecursiveTokenChunker",
    "StrategicRecursiveChunker",
    "SentenceWindowChunker",
    "AdaptiveSentenceWindowChunker",
    "SemanticChunker",
    "SectionAwareChunker",
    "AutoMergeChunker",
    "SmartAutoMergeChunker",
]