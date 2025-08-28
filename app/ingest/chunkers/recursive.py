"""Recursive token chunking with overlap."""

import re
from typing import List

from app.ingest.chunkers.base import BaseChunker, Chunk, ChunkingConfig
from app.ingest.loaders.base import Document
from app.observability.tracing import trace_function


class RecursiveTokenChunker(BaseChunker):
    """Recursive chunker that splits on natural boundaries with overlap."""
    
    def __init__(self, config: ChunkingConfig = None):
        super().__init__(config)
        
        # Define split patterns in order of preference
        self.split_patterns = [
            r'\\n\\n\\n+',  # Multiple paragraph breaks
            r'\\n\\n',      # Paragraph breaks  
            r'\\n',         # Line breaks
            r'\\. ',        # Sentence endings
            r', ',          # Comma separations
            r' ',           # Word boundaries
            r'',            # Character level (last resort)
        ]
        
        # Compile regex patterns
        self.compiled_patterns = [re.compile(pattern) for pattern in self.split_patterns]
    
    @trace_function("recursive_chunk", "chunking")
    def chunk(self, document: Document) -> List[Chunk]:
        """Chunk document using recursive strategy."""
        content = document.content.strip()
        
        if not content:
            return []
        
        # If content is smaller than chunk size, return as single chunk
        if len(content) <= self.config.chunk_size:
            return [self._create_chunk(content, document, 0)]
        
        # Recursively split the content
        chunks = self._recursive_split(content, document, 0)
        
        # Apply overlap between chunks
        overlapped_chunks = self._apply_overlap(chunks, document)
        
        # Merge small chunks if needed
        final_chunks = self._merge_chunks(overlapped_chunks)
        
        return final_chunks
    
    def _recursive_split(
        self, 
        content: str, 
        document: Document, 
        start_index: int
    ) -> List[tuple]:
        """Recursively split content using different separators."""
        if len(content) <= self.config.chunk_size:
            return [(content, start_index)]
        
        # Try each split pattern
        for pattern in self.compiled_patterns:
            parts = pattern.split(content)
            
            if len(parts) > 1:
                # Found a good split point
                chunks = []
                current_pos = 0
                
                for i, part in enumerate(parts):
                    if not part.strip():
                        continue
                    
                    # If part is still too large, recursively split it
                    if len(part) > self.config.chunk_size:
                        sub_chunks = self._recursive_split(part, document, start_index + current_pos)
                        chunks.extend(sub_chunks)
                    else:
                        chunks.append((part, start_index + current_pos))
                    
                    current_pos += len(part) + 1  # +1 for separator
                
                return chunks
        
        # If no good split found, force split at chunk boundary
        return self._force_split(content, start_index)
    
    def _force_split(self, content: str, start_index: int) -> List[tuple]:
        """Force split at chunk boundaries as last resort."""
        chunks = []
        pos = 0
        
        while pos < len(content):
            end_pos = min(pos + self.config.chunk_size, len(content))
            chunk_content = content[pos:end_pos]
            chunks.append((chunk_content, start_index + pos))
            pos = end_pos
        
        return chunks
    
    def _apply_overlap(self, chunks: List[tuple], document: Document) -> List[Chunk]:
        """Apply overlap between chunks."""
        if not chunks or self.config.chunk_overlap <= 0:
            return [
                self._create_chunk(content, document, i) 
                for i, (content, _) in enumerate(chunks)
            ]
        
        overlapped_chunks = []
        
        for i, (content, pos) in enumerate(chunks):
            # Add overlap from previous chunk
            if i > 0 and self.config.chunk_overlap > 0:
                prev_content = chunks[i-1][0]
                overlap_start = max(0, len(prev_content) - self.config.chunk_overlap)
                overlap_text = prev_content[overlap_start:]
                
                # Only add overlap if it doesn't make chunk too long
                if len(content) + len(overlap_text) <= self.config.max_chunk_size:
                    content = overlap_text + "\\n" + content
            
            chunk = self._create_chunk(
                content, 
                document, 
                i,
                {"start_position": pos, "has_overlap": i > 0}
            )
            overlapped_chunks.append(chunk)
        
        return overlapped_chunks


class StrategicRecursiveChunker(BaseChunker):
    """Enhanced recursive chunker with strategic splitting."""
    
    def __init__(self, config: ChunkingConfig = None):
        super().__init__(config)
        
        # Define strategic split points with priorities
        self.strategic_splits = [
            # Document structure
            (r'\\n#{1,6}\\s+', 'header'),           # Markdown headers
            (r'\\n\\n\\n+', 'section_break'),       # Multiple line breaks
            (r'\\n\\n', 'paragraph_break'),         # Paragraph breaks
            
            # Semantic boundaries
            (r'\\. (?=[A-Z])', 'sentence_end'),     # Sentence endings (followed by capital)
            (r'[.!?]\\s+', 'punctuation'),         # Other punctuation
            
            # List boundaries
            (r'\\n[-*+]\\s+', 'list_item'),        # Markdown list items
            (r'\\n\\d+\\.\\s+', 'numbered_list'),   # Numbered lists
            
            # Code boundaries (for markdown)
            (r'\\n```[\\s\\S]*?\\n```\\n', 'code_block'),  # Code blocks
            (r'`[^`]+`', 'inline_code'),            # Inline code
            
            # General boundaries
            (r'\\n', 'line_break'),                 # Line breaks
            (r'[,;:]\\s+', 'punctuation_break'),   # Comma, semicolon, colon
            (r'\\s+', 'word_break'),                # Word boundaries
        ]
        
        self.compiled_strategic = [
            (re.compile(pattern), split_type) 
            for pattern, split_type in self.strategic_splits
        ]
    
    @trace_function("strategic_chunk", "chunking")
    def chunk(self, document: Document) -> List[Chunk]:
        """Chunk using strategic recursive approach."""
        content = document.content.strip()
        
        if not content:
            return []
        
        if len(content) <= self.config.chunk_size:
            return [self._create_chunk(content, document, 0)]
        
        # Find strategic split points
        splits = self._find_strategic_splits(content)
        
        # Create chunks with strategic awareness
        chunks = self._create_strategic_chunks(content, splits, document)
        
        # Apply overlap and merge
        overlapped = self._apply_strategic_overlap(chunks, document)
        final_chunks = self._merge_chunks(overlapped)
        
        return final_chunks
    
    def _find_strategic_splits(self, content: str) -> List[tuple]:
        """Find all strategic split points in content."""
        splits = []
        
        for pattern, split_type in self.compiled_strategic:
            for match in pattern.finditer(content):
                splits.append((match.start(), match.end(), split_type))
        
        # Sort by position
        splits.sort(key=lambda x: x[0])
        
        # Remove overlapping splits (keep higher priority)
        filtered_splits = []
        last_end = 0
        
        for start, end, split_type in splits:
            if start >= last_end:
                filtered_splits.append((start, end, split_type))
                last_end = end
        
        return filtered_splits
    
    def _create_strategic_chunks(
        self, 
        content: str, 
        splits: List[tuple], 
        document: Document
    ) -> List[Chunk]:
        """Create chunks using strategic split points."""
        chunks = []
        chunk_start = 0
        chunk_index = 0
        
        for split_start, split_end, split_type in splits:
            # Check if adding this split would exceed chunk size
            potential_chunk = content[chunk_start:split_end]
            
            if len(potential_chunk) > self.config.chunk_size and chunk_start < split_start:
                # Create chunk up to this split
                chunk_content = content[chunk_start:split_start].strip()
                if chunk_content:
                    chunk = self._create_chunk(
                        chunk_content,
                        document,
                        chunk_index,
                        {
                            "split_type": split_type,
                            "strategic_split": True,
                            "start_pos": chunk_start,
                            "end_pos": split_start,
                        }
                    )
                    chunks.append(chunk)
                    chunk_index += 1
                
                chunk_start = split_start
            
            # If we're at the end and have remaining content
            elif split_end == len(content):
                remaining_content = content[chunk_start:].strip()
                if remaining_content:
                    chunk = self._create_chunk(
                        remaining_content,
                        document,
                        chunk_index,
                        {
                            "split_type": "end",
                            "strategic_split": True,
                            "start_pos": chunk_start,
                            "end_pos": len(content),
                        }
                    )
                    chunks.append(chunk)
        
        # Handle any remaining content
        if chunk_start < len(content):
            remaining_content = content[chunk_start:].strip()
            if remaining_content:
                chunk = self._create_chunk(
                    remaining_content,
                    document,
                    len(chunks),
                    {
                        "split_type": "remainder",
                        "strategic_split": False,
                        "start_pos": chunk_start,
                        "end_pos": len(content),
                    }
                )
                chunks.append(chunk)
        
        return chunks
    
    def _apply_strategic_overlap(self, chunks: List[Chunk], document: Document) -> List[Chunk]:
        """Apply intelligent overlap based on split types."""
        if not chunks or self.config.chunk_overlap <= 0:
            return chunks
        
        overlapped_chunks = []
        
        for i, chunk in enumerate(chunks):
            content = chunk.content
            
            # Determine overlap strategy based on split type
            if i > 0:
                prev_chunk = chunks[i-1]
                split_type = chunk.metadata.get("split_type", "unknown")
                
                # More overlap for structural boundaries
                if split_type in ["header", "section_break"]:
                    overlap_size = min(self.config.chunk_overlap * 2, len(prev_chunk.content))
                elif split_type in ["paragraph_break", "sentence_end"]:
                    overlap_size = self.config.chunk_overlap
                else:
                    overlap_size = self.config.chunk_overlap // 2
                
                # Extract overlap from previous chunk
                if overlap_size > 0:
                    overlap_start = max(0, len(prev_chunk.content) - overlap_size)
                    overlap_text = prev_chunk.content[overlap_start:]
                    
                    # Add overlap if it doesn't exceed max chunk size
                    if len(content) + len(overlap_text) <= self.config.max_chunk_size:
                        content = overlap_text + "\\n" + content
            
            # Create new chunk with overlap
            new_metadata = chunk.metadata.copy()
            new_metadata["has_strategic_overlap"] = i > 0
            
            new_chunk = Chunk(
                content=content,
                source=chunk.source,
                metadata=new_metadata
            )
            overlapped_chunks.append(new_chunk)
        
        return overlapped_chunks