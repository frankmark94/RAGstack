"""Semantic chunking using change-point detection."""

from typing import List, Optional, Tuple

import numpy as np

from app.ingest.chunkers.base import BaseChunker, Chunk, ChunkingConfig
from app.ingest.loaders.base import Document
from app.observability.tracing import trace_function


class SemanticChunker(BaseChunker):
    """Chunks documents based on semantic similarity using change-point detection."""
    
    def __init__(self, config: ChunkingConfig = None, embedding_model: Optional[str] = None):
        super().__init__(config)
        self.embedding_model = embedding_model or "sentence-transformers/all-MiniLM-L6-v2"
        self.model = None
        self._init_model()
    
    def _init_model(self):
        """Initialize the sentence transformer model."""
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(self.embedding_model)
            self.logger.info(f"Initialized semantic chunker with {self.embedding_model}")
        except ImportError:
            self.logger.error("sentence-transformers required for semantic chunking")
            raise
    
    @trace_function("semantic_chunk", "chunking")
    def chunk(self, document: Document) -> List[Chunk]:
        """Chunk document using semantic similarity."""
        content = document.content.strip()
        
        if not content:
            return []
        
        # Split into sentences first
        sentences = self._split_into_sentences(content)
        
        if len(sentences) <= 1:
            return [self._create_chunk(content, document, 0)]
        
        # Get embeddings for sentences
        embeddings = self._get_sentence_embeddings(sentences)
        
        # Find semantic boundaries using change-point detection
        boundaries = self._find_semantic_boundaries(embeddings, sentences)
        
        # Create chunks based on boundaries
        chunks = self._create_semantic_chunks(sentences, boundaries, document)
        
        # Apply post-processing
        chunks = self._post_process_chunks(chunks)
        
        return chunks
    
    def _split_into_sentences(self, content: str) -> List[str]:
        """Split content into sentences."""
        try:
            import nltk
            from nltk.tokenize import sent_tokenize
            
            # Download required NLTK data if needed
            try:
                nltk.data.find('tokenizers/punkt')
            except LookupError:
                nltk.download('punkt')
            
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
    
    def _get_sentence_embeddings(self, sentences: List[str]) -> np.ndarray:
        """Get embeddings for sentences."""
        if not self.model:
            raise RuntimeError("Model not initialized")
        
        # Batch encode sentences
        embeddings = self.model.encode(sentences, show_progress_bar=False)
        return embeddings
    
    def _find_semantic_boundaries(self, embeddings: np.ndarray, sentences: List[str]) -> List[int]:
        """Find semantic boundaries using cosine similarity change-point detection."""
        if len(embeddings) < 2:
            return [0, len(embeddings)]
        
        # Calculate cosine similarities between adjacent sentences
        similarities = []
        for i in range(len(embeddings) - 1):
            sim = self._cosine_similarity(embeddings[i], embeddings[i + 1])
            similarities.append(sim)
        
        # Find change points where similarity drops significantly
        boundaries = [0]  # Always start with first sentence
        
        if len(similarities) > 1:
            # Use threshold-based approach
            mean_sim = np.mean(similarities)
            std_sim = np.std(similarities)
            threshold = mean_sim - (self.config.semantic_threshold * std_sim)
            
            for i, sim in enumerate(similarities):
                if sim < threshold:
                    boundaries.append(i + 1)
        
        boundaries.append(len(sentences))  # Always end with last sentence
        
        # Remove duplicate boundaries and ensure minimum chunk size
        boundaries = self._filter_boundaries(boundaries, sentences)
        
        return boundaries
    
    def _cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """Calculate cosine similarity between two vectors."""
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return dot_product / (norm1 * norm2)
    
    def _filter_boundaries(self, boundaries: List[int], sentences: List[str]) -> List[int]:
        """Filter boundaries to ensure minimum chunk sizes."""
        filtered = [boundaries[0]]
        
        for i in range(1, len(boundaries)):
            # Check if chunk would be too small
            start_idx = filtered[-1]
            end_idx = boundaries[i]
            
            chunk_text = ' '.join(sentences[start_idx:end_idx])
            
            if len(chunk_text) >= self.config.min_chunk_size or i == len(boundaries) - 1:
                filtered.append(end_idx)
            # Otherwise, skip this boundary (merge with next chunk)
        
        return filtered
    
    def _create_semantic_chunks(
        self, 
        sentences: List[str], 
        boundaries: List[int], 
        document: Document
    ) -> List[Chunk]:
        """Create chunks based on semantic boundaries."""
        chunks = []
        
        for i in range(len(boundaries) - 1):
            start_idx = boundaries[i]
            end_idx = boundaries[i + 1]
            
            chunk_sentences = sentences[start_idx:end_idx]
            chunk_content = ' '.join(chunk_sentences)
            
            if not chunk_content.strip():
                continue
            
            # Create chunk with semantic metadata
            chunk = self._create_chunk(
                chunk_content,
                document,
                i,
                {
                    "sentence_start_idx": start_idx,
                    "sentence_end_idx": end_idx,
                    "sentence_count": len(chunk_sentences),
                    "semantic_boundary": True,
                }
            )
            chunks.append(chunk)
        
        return chunks
    
    def _post_process_chunks(self, chunks: List[Chunk]) -> List[Chunk]:
        """Post-process chunks to handle size constraints."""
        processed_chunks = []
        
        for chunk in chunks:
            # If chunk is too large, split it further
            if len(chunk.content) > self.config.max_chunk_size:
                sub_chunks = self._split_large_chunk(chunk)
                processed_chunks.extend(sub_chunks)
            else:
                processed_chunks.append(chunk)
        
        # Merge very small chunks
        final_chunks = self._merge_small_chunks(processed_chunks)
        
        return final_chunks
    
    def _split_large_chunk(self, chunk: Chunk) -> List[Chunk]:
        """Split a chunk that's too large."""
        # Fall back to sentence-level splitting
        sentences = self._split_into_sentences(chunk.content)
        
        sub_chunks = []
        current_content = []
        current_length = 0
        
        for sentence in sentences:
            sentence_length = len(sentence)
            
            if current_length + sentence_length > self.config.chunk_size and current_content:
                # Create sub-chunk
                sub_chunk_content = ' '.join(current_content)
                sub_chunk = Chunk(
                    content=sub_chunk_content,
                    source=f"{chunk.source}-{len(sub_chunks)}",
                    metadata={
                        **chunk.metadata,
                        "is_sub_chunk": True,
                        "parent_chunk_id": chunk.metadata.get("chunk_id"),
                    }
                )
                sub_chunks.append(sub_chunk)
                
                current_content = [sentence]
                current_length = sentence_length
            else:
                current_content.append(sentence)
                current_length += sentence_length
        
        # Add remaining content
        if current_content:
            sub_chunk_content = ' '.join(current_content)
            sub_chunk = Chunk(
                content=sub_chunk_content,
                source=f"{chunk.source}-{len(sub_chunks)}",
                metadata={
                    **chunk.metadata,
                    "is_sub_chunk": True,
                    "parent_chunk_id": chunk.metadata.get("chunk_id"),
                }
            )
            sub_chunks.append(sub_chunk)
        
        return sub_chunks
    
    def _merge_small_chunks(self, chunks: List[Chunk]) -> List[Chunk]:
        """Merge chunks that are too small."""
        if not chunks:
            return chunks
        
        merged = []
        current_chunk = chunks[0]
        
        for next_chunk in chunks[1:]:
            # Check if current chunk is too small and can be merged
            if (
                len(current_chunk.content) < self.config.min_chunk_size
                and len(current_chunk.content) + len(next_chunk.content) <= self.config.max_chunk_size
            ):
                # Merge chunks
                merged_content = current_chunk.content + "\\n\\n" + next_chunk.content
                merged_metadata = current_chunk.metadata.copy()
                merged_metadata.update({
                    "merged_with": next_chunk.metadata.get("chunk_id"),
                    "is_merged_semantic": True,
                })
                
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


class ChangePointDetector:
    """Advanced change-point detection for semantic chunking."""
    
    def __init__(self, min_chunk_size: int = 100):
        self.min_chunk_size = min_chunk_size
    
    def find_changepoints(self, embeddings: np.ndarray, penalty: float = 1.0) -> List[int]:
        """Find change points using the PELT algorithm (simplified version)."""
        n = len(embeddings)
        if n < 2:
            return [0, n]
        
        # Calculate cumulative sum of squared differences
        costs = self._calculate_costs(embeddings)
        
        # Dynamic programming approach
        F = [0] + [float('inf')] * n
        cp = [0] * (n + 1)
        
        for t in range(1, n + 1):
            for s in range(t):
                cost = costs[s][t] + penalty
                if F[s] + cost < F[t]:
                    F[t] = F[s] + cost
                    cp[t] = s
        
        # Backtrack to find change points
        changepoints = []
        t = n
        while t > 0:
            changepoints.append(t)
            t = cp[t]
        
        changepoints.reverse()
        return changepoints[:-1] + [n]  # Remove duplicate end point
    
    def _calculate_costs(self, embeddings: np.ndarray) -> List[List[float]]:
        """Calculate cost matrix for segments."""
        n = len(embeddings)
        costs = [[0.0] * (n + 1) for _ in range(n + 1)]
        
        for i in range(n):
            for j in range(i + 1, n + 1):
                segment = embeddings[i:j]
                if len(segment) > 1:
                    # Calculate variance as cost (simplified)
                    mean_embedding = np.mean(segment, axis=0)
                    variance = np.mean([
                        np.sum((emb - mean_embedding) ** 2) 
                        for emb in segment
                    ])
                    costs[i][j] = variance * (j - i)
                else:
                    costs[i][j] = 0.0
        
        return costs