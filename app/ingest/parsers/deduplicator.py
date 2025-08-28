"""Document deduplication preprocessor."""

import hashlib
from typing import Dict, List, Optional, Set

from app.ingest.loaders.base import Document
from app.ingest.parsers.base import BasePreprocessor
from app.observability.tracing import trace_function


class DocumentDeduplicator(BasePreprocessor):
    """Removes duplicate documents based on content similarity."""
    
    def __init__(self, config=None):
        super().__init__(config)
        self.seen_hashes: Set[str] = set()
        self.seen_contents: Dict[str, Document] = {}
        self.similarity_cache: Dict[tuple, float] = {}
    
    @trace_function("deduplicate_documents", "preprocessing")
    def process(self, document: Document) -> Optional[Document]:
        """Check for duplicates and filter if needed."""
        if self.should_skip(document):
            return None
        
        if not self.config.enable_deduplication:
            return document
        
        # Quick exact duplicate check using content hash
        content_hash = self._compute_content_hash(document.content)
        
        if content_hash in self.seen_hashes:
            self.logger.debug(f"Exact duplicate found: {document.source}")
            return None
        
        # Near-duplicate check using similarity
        if self.config.similarity_threshold < 1.0:
            similar_doc = self._find_similar_document(document)
            if similar_doc:
                self.logger.debug(f"Similar duplicate found: {document.source} (similar to {similar_doc.source})")
                return None
        
        # Store document for future comparisons
        self.seen_hashes.add(content_hash)
        if len(self.seen_contents) < 1000:  # Limit memory usage
            self.seen_contents[content_hash] = document
        
        return document
    
    def _compute_content_hash(self, content: str) -> str:
        """Compute hash of normalized content."""
        # Normalize content for hashing
        normalized = content.lower().strip()
        normalized = ' '.join(normalized.split())  # Normalize whitespace
        
        return hashlib.sha256(normalized.encode('utf-8')).hexdigest()
    
    def _find_similar_document(self, document: Document) -> Optional[Document]:
        """Find similar document using various similarity metrics."""
        for existing_doc in self.seen_contents.values():
            similarity = self._compute_similarity(document.content, existing_doc.content)
            
            if similarity >= self.config.similarity_threshold:
                return existing_doc
        
        return None
    
    def _compute_similarity(self, content1: str, content2: str) -> float:
        """Compute similarity between two documents."""
        # Use Jaccard similarity for efficiency
        return self._jaccard_similarity(content1, content2)
    
    def _jaccard_similarity(self, content1: str, content2: str) -> float:
        """Compute Jaccard similarity between two texts."""
        # Convert to word sets
        words1 = set(content1.lower().split())
        words2 = set(content2.lower().split())
        
        if not words1 and not words2:
            return 1.0
        
        intersection = words1.intersection(words2)
        union = words1.union(words2)
        
        return len(intersection) / len(union) if union else 0.0
    
    def reset(self) -> None:
        """Reset deduplication state."""
        self.seen_hashes.clear()
        self.seen_contents.clear()
        self.similarity_cache.clear()


class SemanticDeduplicator(BasePreprocessor):
    """Advanced deduplicator using semantic similarity."""
    
    def __init__(self, config=None, embedding_model: Optional[str] = None):
        super().__init__(config)
        self.embedding_model = embedding_model or "sentence-transformers/all-MiniLM-L6-v2"
        self.model = None
        self.document_embeddings: List[tuple] = []  # (embedding, document)
        self._init_model()
    
    def _init_model(self):
        """Initialize embedding model."""
        try:
            from sentence_transformers import SentenceTransformer
            import numpy as np
            
            self.model = SentenceTransformer(self.embedding_model)
            self.np = np
            self.logger.info(f"Initialized semantic deduplicator with {self.embedding_model}")
            
        except ImportError:
            self.logger.warning("sentence-transformers not available, semantic deduplication disabled")
            self.config.enable_deduplication = False
    
    @trace_function("semantic_deduplicate", "preprocessing")
    def process(self, document: Document) -> Optional[Document]:
        """Check for semantic duplicates."""
        if self.should_skip(document):
            return None
        
        if not self.config.enable_deduplication or not self.model:
            return document
        
        # Compute embedding for the document
        try:
            content_for_embedding = document.content[:1000]  # Use first 1000 chars
            embedding = self.model.encode(content_for_embedding)
            
            # Check similarity with existing documents
            for existing_embedding, existing_doc in self.document_embeddings:
                similarity = self._cosine_similarity(embedding, existing_embedding)
                
                if similarity >= self.config.similarity_threshold:
                    self.logger.debug(
                        f"Semantic duplicate found: {document.source} "
                        f"(similarity: {similarity:.3f} with {existing_doc.source})"
                    )
                    return None
            
            # Store embedding for future comparisons (limit memory usage)
            if len(self.document_embeddings) < 500:
                self.document_embeddings.append((embedding, document))
            
            return document
            
        except Exception as e:
            self.logger.warning(f"Semantic deduplication failed for {document.source}: {e}")
            return document
    
    def _cosine_similarity(self, embedding1, embedding2) -> float:
        """Compute cosine similarity between embeddings."""
        dot_product = self.np.dot(embedding1, embedding2)
        norm1 = self.np.linalg.norm(embedding1)
        norm2 = self.np.linalg.norm(embedding2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return dot_product / (norm1 * norm2)
    
    def reset(self) -> None:
        """Reset deduplication state."""
        self.document_embeddings.clear()


class MinHashDeduplicator(BasePreprocessor):
    """MinHash-based deduplicator for large-scale deduplication."""
    
    def __init__(self, config=None, num_hashes: int = 128, shingle_size: int = 5):
        super().__init__(config)
        self.num_hashes = num_hashes
        self.shingle_size = shingle_size
        self.minhashes: Dict[str, tuple] = {}  # source -> (minhash, document)
        self._init_minhash()
    
    def _init_minhash(self):
        """Initialize MinHash components."""
        try:
            import mmh3
            self.mmh3 = mmh3
            self.logger.info(f"Initialized MinHash deduplicator with {self.num_hashes} hashes")
        except ImportError:
            self.logger.warning("mmh3 not available, MinHash deduplication disabled")
            self.config.enable_deduplication = False
    
    @trace_function("minhash_deduplicate", "preprocessing")
    def process(self, document: Document) -> Optional[Document]:
        """Check for near-duplicates using MinHash."""
        if self.should_skip(document):
            return None
        
        if not self.config.enable_deduplication or not hasattr(self, 'mmh3'):
            return document
        
        try:
            # Compute MinHash signature
            minhash = self._compute_minhash(document.content)
            
            # Check similarity with existing documents
            for existing_minhash, existing_doc in self.minhashes.values():
                similarity = self._minhash_similarity(minhash, existing_minhash)
                
                if similarity >= self.config.similarity_threshold:
                    self.logger.debug(
                        f"MinHash duplicate found: {document.source} "
                        f"(similarity: {similarity:.3f} with {existing_doc.source})"
                    )
                    return None
            
            # Store MinHash for future comparisons
            if len(self.minhashes) < 10000:  # Limit memory usage
                self.minhashes[document.source] = (minhash, document)
            
            return document
            
        except Exception as e:
            self.logger.warning(f"MinHash deduplication failed for {document.source}: {e}")
            return document
    
    def _compute_minhash(self, content: str) -> List[int]:
        """Compute MinHash signature for content."""
        # Create shingles (k-grams)
        words = content.lower().split()
        shingles = set()
        
        for i in range(len(words) - self.shingle_size + 1):
            shingle = ' '.join(words[i:i + self.shingle_size])
            shingles.add(shingle)
        
        # Compute MinHash
        minhash = []
        for i in range(self.num_hashes):
            min_hash = float('inf')
            for shingle in shingles:
                hash_val = self.mmh3.hash(shingle, seed=i)
                min_hash = min(min_hash, hash_val)
            minhash.append(min_hash)
        
        return minhash
    
    def _minhash_similarity(self, minhash1: List[int], minhash2: List[int]) -> float:
        """Compute Jaccard similarity estimate from MinHash signatures."""
        matches = sum(1 for h1, h2 in zip(minhash1, minhash2) if h1 == h2)
        return matches / len(minhash1)
    
    def reset(self) -> None:
        """Reset deduplication state."""
        self.minhashes.clear()