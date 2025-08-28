"""Auto-merge chunking that merges tiny fragments to target token ranges."""

from typing import List, Optional

from app.ingest.chunkers.base import BaseChunker, Chunk, ChunkingConfig
from app.ingest.loaders.base import Document
from app.observability.tracing import trace_function


class AutoMergeChunker(BaseChunker):
    """Chunker that automatically merges small adjacent chunks."""
    
    def __init__(self, config: ChunkingConfig = None):
        super().__init__(config)
        self.target_chunk_size = config.target_chunk_size if config else 800
        self.merge_threshold = config.merge_threshold if config else 0.5
    
    @trace_function("auto_merge_chunk", "chunking")
    def chunk(self, document: Document) -> List[Chunk]:
        """Chunk document with auto-merging of small fragments."""
        content = document.content.strip()
        
        if not content:
            return []
        
        # First, create initial chunks using a base strategy
        initial_chunks = self._create_initial_chunks(document)
        
        if not initial_chunks:
            return []
        
        # Auto-merge small chunks
        merged_chunks = self._auto_merge_chunks(initial_chunks)
        
        # Final size validation and splitting
        final_chunks = self._validate_chunk_sizes(merged_chunks)
        
        return final_chunks
    
    def _create_initial_chunks(self, document: Document) -> List[Chunk]:
        """Create initial chunks using recursive strategy."""
        from app.ingest.chunkers.recursive import RecursiveTokenChunker
        
        # Use smaller initial chunk size to allow for merging
        initial_config = ChunkingConfig(
            chunk_size=self.config.chunk_size // 2,
            chunk_overlap=self.config.chunk_overlap // 2,
            min_chunk_size=self.config.min_chunk_size // 2,
            max_chunk_size=self.config.max_chunk_size,
        )
        
        initial_chunker = RecursiveTokenChunker(initial_config)
        chunks = initial_chunker.chunk(document)
        
        # Add auto-merge metadata
        for chunk in chunks:
            chunk.metadata['initial_auto_merge_chunk'] = True
            chunk.metadata['target_size'] = self.target_chunk_size
        
        return chunks
    
    def _auto_merge_chunks(self, chunks: List[Chunk]) -> List[Chunk]:
        """Automatically merge small adjacent chunks."""
        if not chunks:
            return chunks
        
        merged_chunks = []
        current_chunk = chunks[0]
        
        for next_chunk in chunks[1:]:
            # Check if current chunk should be merged with next
            should_merge = self._should_merge_chunks(current_chunk, next_chunk)
            
            if should_merge:
                # Merge chunks
                current_chunk = self._merge_two_chunks(current_chunk, next_chunk)
            else:
                # Keep current chunk and move to next
                merged_chunks.append(current_chunk)
                current_chunk = next_chunk
        
        # Don't forget the last chunk
        merged_chunks.append(current_chunk)
        
        # Recursively merge if more merging is possible
        if self._has_more_mergeable_chunks(merged_chunks):
            return self._auto_merge_chunks(merged_chunks)
        
        return merged_chunks
    
    def _should_merge_chunks(self, chunk1: Chunk, chunk2: Chunk) -> bool:
        """Determine if two chunks should be merged."""
        # Check if either chunk is below target size
        size1 = len(chunk1.content)
        size2 = len(chunk2.content)
        
        # Merge if first chunk is significantly smaller than target
        if size1 < self.target_chunk_size * self.merge_threshold:
            combined_size = size1 + size2
            
            # Only merge if combined size doesn't exceed max size
            if combined_size <= self.config.max_chunk_size:
                return True
        
        # Merge if both chunks are small
        if (
            size1 < self.target_chunk_size * 0.3
            and size2 < self.target_chunk_size * 0.3
            and size1 + size2 <= self.config.max_chunk_size
        ):
            return True
        
        # Check semantic similarity for merging decision
        if self._are_chunks_semantically_related(chunk1, chunk2):
            combined_size = size1 + size2
            if combined_size <= self.target_chunk_size * 1.2:  # Allow slight overflow for related content
                return True
        
        return False
    
    def _are_chunks_semantically_related(self, chunk1: Chunk, chunk2: Chunk) -> bool:
        """Check if chunks are semantically related."""
        # Simple heuristics for semantic relatedness
        
        # Check if they're from the same section/document part
        if (
            chunk1.metadata.get('section_title') == chunk2.metadata.get('section_title')
            and chunk1.metadata.get('section_title') is not None
        ):
            return True
        
        # Check for topic continuity using simple keyword overlap
        words1 = set(chunk1.content.lower().split())
        words2 = set(chunk2.content.lower().split())
        
        # Remove common stop words
        stop_words = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
            'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'have',
            'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should',
            'may', 'might', 'can', 'this', 'that', 'these', 'those'
        }
        
        words1 = words1 - stop_words
        words2 = words2 - stop_words
        
        if not words1 or not words2:
            return False
        
        # Calculate Jaccard similarity
        intersection = words1.intersection(words2)
        union = words1.union(words2)
        
        jaccard_similarity = len(intersection) / len(union) if union else 0
        
        # Threshold for semantic relatedness
        return jaccard_similarity > 0.15
    
    def _merge_two_chunks(self, chunk1: Chunk, chunk2: Chunk) -> Chunk:
        """Merge two chunks into one."""
        # Combine content with appropriate separator
        separator = self._determine_separator(chunk1.content, chunk2.content)
        merged_content = chunk1.content + separator + chunk2.content
        
        # Combine metadata
        merged_metadata = chunk1.metadata.copy()
        merged_metadata.update({
            'merged_with': chunk2.metadata.get('chunk_id'),
            'merged_chunks': merged_metadata.get('merged_chunks', []) + [chunk2.metadata.get('chunk_id')],
            'merge_count': merged_metadata.get('merge_count', 0) + 1,
            'final_chunk_size': len(merged_content),
            'is_auto_merged': True,
        })
        
        # Preserve important metadata from second chunk
        if chunk2.metadata.get('section_title') and not merged_metadata.get('section_title'):
            merged_metadata['section_title'] = chunk2.metadata['section_title']
        
        if chunk2.metadata.get('page_number'):
            pages = merged_metadata.get('page_numbers', [merged_metadata.get('page_number', 1)])
            if chunk2.metadata['page_number'] not in pages:
                pages.append(chunk2.metadata['page_number'])
            merged_metadata['page_numbers'] = pages
        
        return Chunk(
            content=merged_content,
            source=chunk1.source,  # Keep original source
            metadata=merged_metadata
        )
    
    def _determine_separator(self, content1: str, content2: str) -> str:
        """Determine appropriate separator between merged chunks."""
        # If first chunk ends with punctuation, use paragraph break
        if content1.rstrip() and content1.rstrip()[-1] in '.!?':
            return '\\n\\n'
        
        # If first chunk ends with colon, use single newline
        if content1.rstrip() and content1.rstrip()[-1] == ':':
            return '\\n'
        
        # If second chunk starts with list marker, use single newline
        content2_stripped = content2.lstrip()
        if content2_stripped and (
            content2_stripped.startswith(('-', '*', '+')) or
            content2_stripped[0].isdigit()
        ):
            return '\\n'
        
        # Default to paragraph break
        return '\\n\\n'
    
    def _has_more_mergeable_chunks(self, chunks: List[Chunk]) -> bool:
        """Check if there are still chunks that can be merged."""
        for i in range(len(chunks) - 1):
            if self._should_merge_chunks(chunks[i], chunks[i + 1]):
                return True
        return False
    
    def _validate_chunk_sizes(self, chunks: List[Chunk]) -> List[Chunk]:
        """Validate and adjust chunk sizes."""
        validated_chunks = []
        
        for chunk in chunks:
            content_length = len(chunk.content)
            
            # Skip chunks that are too small (shouldn't happen after merging)
            if content_length < self.config.min_chunk_size:
                self.logger.debug(f"Skipping very small chunk: {content_length} chars")
                continue
            
            # Split chunks that are too large
            if content_length > self.config.max_chunk_size:
                sub_chunks = self._split_oversized_chunk(chunk)
                validated_chunks.extend(sub_chunks)
            else:
                validated_chunks.append(chunk)
        
        return validated_chunks
    
    def _split_oversized_chunk(self, chunk: Chunk) -> List[Chunk]:
        """Split an oversized chunk."""
        content = chunk.content
        sub_chunks = []
        
        # Try to split at natural boundaries
        paragraphs = content.split('\\n\\n')
        current_content = []
        current_length = 0
        sub_chunk_index = 0
        
        for paragraph in paragraphs:
            paragraph_length = len(paragraph)
            
            if (
                current_length + paragraph_length > self.config.chunk_size
                and current_content
            ):
                # Create sub-chunk
                sub_content = '\\n\\n'.join(current_content)
                sub_chunk = self._create_sub_chunk(chunk, sub_content, sub_chunk_index)
                sub_chunks.append(sub_chunk)
                
                current_content = [paragraph]
                current_length = paragraph_length
                sub_chunk_index += 1
            else:
                current_content.append(paragraph)
                current_length += paragraph_length
        
        # Add remaining content
        if current_content:
            sub_content = '\\n\\n'.join(current_content)
            sub_chunk = self._create_sub_chunk(chunk, sub_content, sub_chunk_index)
            sub_chunks.append(sub_chunk)
        
        return sub_chunks
    
    def _create_sub_chunk(self, parent_chunk: Chunk, content: str, index: int) -> Chunk:
        """Create a sub-chunk from an oversized chunk."""
        sub_metadata = parent_chunk.metadata.copy()
        sub_metadata.update({
            'is_split_from_merged': True,
            'parent_chunk_id': parent_chunk.metadata.get('chunk_id'),
            'split_index': index,
            'split_reason': 'oversized_after_merge',
        })
        
        return Chunk(
            content=content,
            source=f"{parent_chunk.source}-{index}",
            metadata=sub_metadata
        )


class SmartAutoMergeChunker(AutoMergeChunker):
    """Enhanced auto-merge chunker with advanced merging strategies."""
    
    def __init__(self, config: ChunkingConfig = None, embedding_model: Optional[str] = None):
        super().__init__(config)
        self.embedding_model = embedding_model
        self.semantic_model = None
        self._init_semantic_model()
    
    def _init_semantic_model(self):
        """Initialize semantic similarity model."""
        if not self.embedding_model:
            return
        
        try:
            from sentence_transformers import SentenceTransformer
            self.semantic_model = SentenceTransformer(self.embedding_model)
            self.logger.info(f"Initialized semantic model for auto-merge: {self.embedding_model}")
        except ImportError:
            self.logger.warning("sentence-transformers not available for semantic merging")
    
    def _are_chunks_semantically_related(self, chunk1: Chunk, chunk2: Chunk) -> bool:
        """Enhanced semantic relatedness check."""
        # Use parent class heuristics first
        if super()._are_chunks_semantically_related(chunk1, chunk2):
            return True
        
        # If semantic model available, use it
        if self.semantic_model:
            return self._compute_semantic_similarity(chunk1, chunk2) > 0.7
        
        # Additional heuristics
        return self._check_structural_continuity(chunk1, chunk2)
    
    def _compute_semantic_similarity(self, chunk1: Chunk, chunk2: Chunk) -> float:
        """Compute semantic similarity using embeddings."""
        if not self.semantic_model:
            return 0.0
        
        try:
            # Use first 200 chars for similarity computation (efficiency)
            text1 = chunk1.content[:200]
            text2 = chunk2.content[:200]
            
            embeddings = self.semantic_model.encode([text1, text2])
            
            # Compute cosine similarity
            dot_product = embeddings[0] @ embeddings[1]
            norm1 = (embeddings[0] @ embeddings[0]) ** 0.5
            norm2 = (embeddings[1] @ embeddings[1]) ** 0.5
            
            if norm1 == 0 or norm2 == 0:
                return 0.0
            
            return dot_product / (norm1 * norm2)
            
        except Exception as e:
            self.logger.debug(f"Semantic similarity computation failed: {e}")
            return 0.0
    
    def _check_structural_continuity(self, chunk1: Chunk, chunk2: Chunk) -> bool:
        """Check for structural continuity between chunks."""
        content1 = chunk1.content.strip()
        content2 = chunk2.content.strip()
        
        # Check if first chunk ends with incomplete structure
        incomplete_endings = [
            ':',  # Colon suggesting list or explanation follows
            ',',  # Comma suggesting continuation
            'and', 'or', 'but', 'however', 'therefore',  # Conjunctions
        ]
        
        for ending in incomplete_endings:
            if content1.lower().endswith(ending.lower()):
                return True
        
        # Check if second chunk starts with continuation
        continuation_starts = [
            'moreover', 'furthermore', 'additionally', 'also', 'similarly',
            'in contrast', 'however', 'nevertheless', 'therefore', 'thus',
        ]
        
        for start in continuation_starts:
            if content2.lower().startswith(start.lower()):
                return True
        
        # Check for list continuity
        if self._is_list_continuation(content1, content2):
            return True
        
        return False
    
    def _is_list_continuation(self, content1: str, content2: str) -> bool:
        """Check if chunks are part of the same list."""
        import re
        
        # Check for numbered list continuation
        numbered_pattern = r'^\\s*\\d+\\.'
        if re.search(numbered_pattern, content1, re.MULTILINE) and re.search(numbered_pattern, content2, re.MULTILINE):
            return True
        
        # Check for bullet list continuation
        bullet_pattern = r'^\\s*[-*+]'
        if re.search(bullet_pattern, content1, re.MULTILINE) and re.search(bullet_pattern, content2, re.MULTILINE):
            return True
        
        return False