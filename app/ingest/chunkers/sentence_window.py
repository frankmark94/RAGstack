"""Sentence windowing chunker with overlap."""

from typing import List

from app.ingest.chunkers.base import BaseChunker, Chunk, ChunkingConfig
from app.ingest.loaders.base import Document
from app.observability.tracing import trace_function


class SentenceWindowChunker(BaseChunker):
    """Chunker that creates sliding windows of sentences."""
    
    def __init__(self, config: ChunkingConfig = None):
        super().__init__(config)
    
    @trace_function("sentence_window_chunk", "chunking")
    def chunk(self, document: Document) -> List[Chunk]:
        """Chunk document using sentence windowing."""
        content = document.content.strip()
        
        if not content:
            return []
        
        # Split into sentences
        sentences = self._split_into_sentences(content)
        
        if not sentences:
            return []
        
        # If we have fewer sentences than window size, return single chunk
        if len(sentences) <= self.config.sentence_window_size:
            return [self._create_chunk(' '.join(sentences), document, 0)]
        
        # Create sliding windows
        chunks = self._create_sentence_windows(sentences, document)
        
        # Filter chunks that are too small or too large
        filtered_chunks = self._filter_chunks_by_size(chunks)
        
        return filtered_chunks
    
    def _split_into_sentences(self, content: str) -> List[str]:
        """Split content into sentences."""
        try:
            import nltk
            from nltk.tokenize import sent_tokenize
            
            # Download required NLTK data if needed
            try:
                nltk.data.find('tokenizers/punkt')
            except LookupError:
                nltk.download('punkt', quiet=True)
            
            sentences = sent_tokenize(content)
            return [s.strip() for s in sentences if s.strip()]
            
        except ImportError:
            # Fallback to simple sentence splitting
            self.logger.warning("NLTK not available, using simple sentence splitting")
            return self._simple_sentence_split(content)
    
    def _simple_sentence_split(self, content: str) -> List[str]:
        """Simple sentence splitting fallback."""
        import re
        
        # Split on sentence-ending punctuation followed by whitespace and capital letter
        sentences = re.split(r'(?<=[.!?])\\s+(?=[A-Z])', content)
        return [s.strip() for s in sentences if s.strip()]
    
    def _create_sentence_windows(self, sentences: List[str], document: Document) -> List[Chunk]:
        """Create sliding windows of sentences."""
        chunks = []
        window_size = self.config.sentence_window_size
        overlap = self.config.sentence_overlap
        
        # Calculate step size (how much to advance each window)
        step_size = max(1, window_size - overlap)
        
        i = 0
        chunk_index = 0
        
        while i < len(sentences):
            # Determine window boundaries
            window_end = min(i + window_size, len(sentences))
            window_sentences = sentences[i:window_end]
            
            # Create chunk content
            chunk_content = ' '.join(window_sentences)
            
            # Create chunk with window metadata
            chunk = self._create_chunk(
                chunk_content,
                document,
                chunk_index,
                {
                    "window_start_sentence": i,
                    "window_end_sentence": window_end - 1,
                    "sentence_count": len(window_sentences),
                    "window_size": window_size,
                    "overlap_size": overlap,
                    "is_sentence_window": True,
                }
            )
            chunks.append(chunk)
            
            # Advance to next window
            i += step_size
            chunk_index += 1
            
            # Stop if we've reached the end
            if window_end >= len(sentences):
                break
        
        return chunks
    
    def _filter_chunks_by_size(self, chunks: List[Chunk]) -> List[Chunk]:
        """Filter chunks based on size constraints."""
        filtered = []
        
        for chunk in chunks:
            content_length = len(chunk.content)
            
            # Skip chunks that are too small
            if content_length < self.config.min_chunk_size:
                self.logger.debug(f"Skipping chunk (too small): {content_length} chars")
                continue
            
            # Handle chunks that are too large
            if content_length > self.config.max_chunk_size:
                self.logger.debug(f"Splitting large chunk: {content_length} chars")
                sub_chunks = self._split_large_chunk(chunk)
                filtered.extend(sub_chunks)
            else:
                filtered.append(chunk)
        
        return filtered
    
    def _split_large_chunk(self, chunk: Chunk) -> List[Chunk]:
        """Split a chunk that exceeds maximum size."""
        # Split at character level if sentence windowing produces too large chunks
        content = chunk.content
        sub_chunks = []
        
        start = 0
        sub_chunk_index = 0
        
        while start < len(content):
            end = min(start + self.config.chunk_size, len(content))
            
            # Try to break at sentence boundary if possible
            if end < len(content):
                # Look for sentence endings near the break point
                search_start = max(start, end - 100)  # Look back up to 100 chars
                sentence_break = -1
                
                for i in range(end - 1, search_start - 1, -1):
                    if content[i] in '.!?' and i + 1 < len(content) and content[i + 1] == ' ':
                        sentence_break = i + 1
                        break
                
                if sentence_break > 0:
                    end = sentence_break
            
            sub_content = content[start:end].strip()
            
            if sub_content:
                sub_chunk = Chunk(
                    content=sub_content,
                    source=f"{chunk.source}-{sub_chunk_index}",
                    metadata={
                        **chunk.metadata,
                        "is_split_chunk": True,
                        "parent_chunk_id": chunk.metadata.get("chunk_id"),
                        "split_index": sub_chunk_index,
                    }
                )
                sub_chunks.append(sub_chunk)
                sub_chunk_index += 1
            
            start = end
        
        return sub_chunks


class AdaptiveSentenceWindowChunker(BaseChunker):
    """Adaptive sentence windowing that adjusts window size based on content."""
    
    def __init__(self, config: ChunkingConfig = None):
        super().__init__(config)
        self.min_window_size = 2
        self.max_window_size = 10
    
    @trace_function("adaptive_sentence_window_chunk", "chunking")
    def chunk(self, document: Document) -> List[Chunk]:
        """Chunk document using adaptive sentence windowing."""
        content = document.content.strip()
        
        if not content:
            return []
        
        sentences = self._split_into_sentences(content)
        
        if not sentences:
            return []
        
        if len(sentences) <= self.min_window_size:
            return [self._create_chunk(' '.join(sentences), document, 0)]
        
        # Analyze sentence lengths to determine optimal window size
        window_sizes = self._calculate_adaptive_windows(sentences)
        
        # Create chunks with adaptive windows
        chunks = self._create_adaptive_windows(sentences, window_sizes, document)
        
        return chunks
    
    def _split_into_sentences(self, content: str) -> List[str]:
        """Split content into sentences (same as SentenceWindowChunker)."""
        try:
            import nltk
            from nltk.tokenize import sent_tokenize
            
            try:
                nltk.data.find('tokenizers/punkt')
            except LookupError:
                nltk.download('punkt', quiet=True)
            
            sentences = sent_tokenize(content)
            return [s.strip() for s in sentences if s.strip()]
            
        except ImportError:
            return self._simple_sentence_split(content)
    
    def _simple_sentence_split(self, content: str) -> List[str]:
        """Simple sentence splitting fallback."""
        import re
        sentences = re.split(r'(?<=[.!?])\\s+(?=[A-Z])', content)
        return [s.strip() for s in sentences if s.strip()]
    
    def _calculate_adaptive_windows(self, sentences: List[str]) -> List[int]:
        """Calculate adaptive window sizes based on sentence characteristics."""
        window_sizes = []
        
        for i, sentence in enumerate(sentences):
            sentence_length = len(sentence)
            
            # Base window size on sentence length and context
            if sentence_length < 50:  # Short sentences
                window_size = min(self.max_window_size, 6)
            elif sentence_length < 150:  # Medium sentences
                window_size = min(self.max_window_size, 4)
            else:  # Long sentences
                window_size = min(self.max_window_size, 3)
            
            # Adjust based on surrounding sentences
            if i > 0 and len(sentences[i-1]) < 30:  # Previous sentence was very short
                window_size = min(self.max_window_size, window_size + 1)
            
            if i < len(sentences) - 1 and len(sentences[i+1]) < 30:  # Next sentence is very short
                window_size = min(self.max_window_size, window_size + 1)
            
            window_sizes.append(max(self.min_window_size, window_size))
        
        return window_sizes
    
    def _create_adaptive_windows(
        self, 
        sentences: List[str], 
        window_sizes: List[int], 
        document: Document
    ) -> List[Chunk]:
        """Create chunks with adaptive window sizes."""
        chunks = []
        i = 0
        chunk_index = 0
        
        while i < len(sentences):
            window_size = window_sizes[i]
            window_end = min(i + window_size, len(sentences))
            window_sentences = sentences[i:window_end]
            
            chunk_content = ' '.join(window_sentences)
            
            # Check if chunk meets size requirements
            if len(chunk_content) < self.config.min_chunk_size and i < len(sentences) - window_size:
                # Extend window to meet minimum size
                extended_end = window_end
                while (
                    extended_end < len(sentences) 
                    and len(' '.join(sentences[i:extended_end + 1])) < self.config.min_chunk_size
                ):
                    extended_end += 1
                
                if extended_end <= len(sentences):
                    window_sentences = sentences[i:extended_end]
                    chunk_content = ' '.join(window_sentences)
                    window_end = extended_end
            
            # Create chunk
            chunk = self._create_chunk(
                chunk_content,
                document,
                chunk_index,
                {
                    "adaptive_window_start": i,
                    "adaptive_window_end": window_end - 1,
                    "adaptive_window_size": window_size,
                    "actual_sentences": len(window_sentences),
                    "is_adaptive_window": True,
                }
            )
            chunks.append(chunk)
            
            # Advance with minimal overlap
            overlap_size = max(1, window_size // 3)
            i = window_end - overlap_size
            chunk_index += 1
            
            if window_end >= len(sentences):
                break
        
        return chunks