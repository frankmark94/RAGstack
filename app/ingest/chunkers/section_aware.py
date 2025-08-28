"""Section-aware chunking using document structure."""

import re
from typing import Dict, List, Optional, Tuple

from app.ingest.chunkers.base import BaseChunker, Chunk, ChunkingConfig
from app.ingest.loaders.base import Document
from app.observability.tracing import trace_function


class SectionAwareChunker(BaseChunker):
    """Chunker that respects document structure like headings and sections."""
    
    def __init__(self, config: ChunkingConfig = None):
        super().__init__(config)
        
        # Define section patterns with hierarchical levels
        self.section_patterns = [
            # Markdown headers (level 1-6)
            (r'^#{1}\\s+(.+)$', 'markdown_h1', 1),
            (r'^#{2}\\s+(.+)$', 'markdown_h2', 2),
            (r'^#{3}\\s+(.+)$', 'markdown_h3', 3),
            (r'^#{4}\\s+(.+)$', 'markdown_h4', 4),
            (r'^#{5}\\s+(.+)$', 'markdown_h5', 5),
            (r'^#{6}\\s+(.+)$', 'markdown_h6', 6),
            
            # HTML headers
            (r'<h([1-6])[^>]*>(.+?)</h[1-6]>', 'html_header', None),
            
            # Common document structures
            (r'^([A-Z][A-Z\\s]+)$', 'all_caps_header', 2),  # ALL CAPS headers
            (r'^(\\d+\\.\\s+.+)$', 'numbered_section', 3),   # 1. Section Title
            (r'^([A-Z][\\w\\s]+):$', 'colon_header', 4),     # Title: format
            
            # List structures
            (r'^[-*+]\\s+(.+)$', 'bullet_list', 5),
            (r'^\\d+\\.\\s+(.+)$', 'numbered_list', 5),
        ]
        
        # Compile patterns
        self.compiled_patterns = [
            (re.compile(pattern, re.MULTILINE), section_type, level)
            for pattern, section_type, level in self.section_patterns
        ]
    
    @trace_function("section_aware_chunk", "chunking")
    def chunk(self, document: Document) -> List[Chunk]:
        """Chunk document respecting structural boundaries."""
        content = document.content.strip()
        
        if not content:
            return []
        
        # Find all sections in the document
        sections = self._identify_sections(content)
        
        if not sections:
            # No sections found, fall back to basic chunking
            return self._fallback_chunk(document)
        
        # Create chunks based on sections
        chunks = self._create_section_chunks(content, sections, document)
        
        # Post-process chunks to handle size constraints
        final_chunks = self._post_process_chunks(chunks)
        
        return final_chunks
    
    def _identify_sections(self, content: str) -> List[Dict]:
        """Identify sections in the document."""
        sections = []
        lines = content.split('\\n')
        
        for line_num, line in enumerate(lines):
            line = line.strip()
            if not line:
                continue
            
            # Check against all patterns
            for pattern, section_type, level in self.compiled_patterns:
                match = pattern.match(line)
                if match:
                    # Extract header text
                    if section_type == 'html_header':
                        level = int(match.group(1))
                        header_text = match.group(2)
                    else:
                        header_text = match.group(1) if match.groups() else line
                    
                    sections.append({
                        'line_num': line_num,
                        'text': header_text.strip(),
                        'full_line': line,
                        'type': section_type,
                        'level': level,
                        'start_pos': sum(len(lines[i]) + 1 for i in range(line_num)),
                    })
                    break
        
        return sections
    
    def _create_section_chunks(
        self, 
        content: str, 
        sections: List[Dict], 
        document: Document
    ) -> List[Chunk]:
        """Create chunks based on identified sections."""
        chunks = []
        lines = content.split('\\n')
        
        # Process each section
        for i, section in enumerate(sections):
            # Determine section boundaries
            start_line = section['line_num']
            
            # Find next section at same or higher level (lower level number)
            end_line = len(lines)
            for j in range(i + 1, len(sections)):
                next_section = sections[j]
                if next_section['level'] <= section['level']:
                    end_line = next_section['line_num']
                    break
            
            # Extract section content
            section_lines = lines[start_line:end_line]
            section_content = '\\n'.join(section_lines).strip()
            
            if not section_content:
                continue
            
            # Create chunk(s) for this section
            section_chunks = self._chunk_section(
                section_content, 
                section, 
                document, 
                len(chunks)
            )
            chunks.extend(section_chunks)
        
        # Handle content before first section
        if sections:
            first_section_line = sections[0]['line_num']
            if first_section_line > 0:
                preamble_content = '\\n'.join(lines[:first_section_line]).strip()
                if preamble_content:
                    preamble_chunk = self._create_chunk(
                        preamble_content,
                        document,
                        0,
                        {
                            'section_type': 'preamble',
                            'section_title': 'Document Preamble',
                            'section_level': 0,
                        }
                    )
                    chunks.insert(0, preamble_chunk)
        
        return chunks
    
    def _chunk_section(
        self, 
        section_content: str, 
        section_info: Dict, 
        document: Document, 
        base_chunk_index: int
    ) -> List[Chunk]:
        """Chunk a single section."""
        # If section fits within size limits, create single chunk
        if len(section_content) <= self.config.chunk_size:
            chunk = self._create_chunk(
                section_content,
                document,
                base_chunk_index,
                {
                    'section_type': section_info['type'],
                    'section_title': section_info['text'],
                    'section_level': section_info['level'],
                    'section_line_start': section_info['line_num'],
                    'is_complete_section': True,
                }
            )
            return [chunk]
        
        # Section is too large, need to split it
        return self._split_large_section(section_content, section_info, document, base_chunk_index)
    
    def _split_large_section(
        self, 
        section_content: str, 
        section_info: Dict, 
        document: Document, 
        base_chunk_index: int
    ) -> List[Chunk]:
        """Split a large section while preserving context."""
        chunks = []
        
        # Look for subsections within this section
        subsections = self._find_subsections(section_content, section_info['level'])
        
        if subsections:
            # Split by subsections
            chunks = self._split_by_subsections(
                section_content, 
                subsections, 
                section_info, 
                document, 
                base_chunk_index
            )
        else:
            # No subsections, split by paragraphs/sentences
            chunks = self._split_by_paragraphs(
                section_content, 
                section_info, 
                document, 
                base_chunk_index
            )
        
        return chunks
    
    def _find_subsections(self, content: str, parent_level: int) -> List[Dict]:
        """Find subsections within a section."""
        subsections = []
        lines = content.split('\\n')
        
        for line_num, line in enumerate(lines):
            line = line.strip()
            if not line:
                continue
            
            # Look for headers at deeper levels
            for pattern, section_type, level in self.compiled_patterns:
                if level and level > parent_level:  # Only deeper levels
                    match = pattern.match(line)
                    if match:
                        header_text = match.group(1) if match.groups() else line
                        subsections.append({
                            'line_num': line_num,
                            'text': header_text.strip(),
                            'type': section_type,
                            'level': level,
                        })
                        break
        
        return subsections
    
    def _split_by_subsections(
        self, 
        content: str, 
        subsections: List[Dict], 
        parent_section: Dict, 
        document: Document, 
        base_chunk_index: int
    ) -> List[Chunk]:
        """Split section by subsections."""
        chunks = []
        lines = content.split('\\n')
        
        for i, subsection in enumerate(subsections):
            start_line = subsection['line_num']
            
            # Find end of this subsection
            end_line = len(lines)
            for j in range(i + 1, len(subsections)):
                if subsections[j]['level'] <= subsection['level']:
                    end_line = subsections[j]['line_num']
                    break
            
            # Extract subsection content
            subsection_lines = lines[start_line:end_line]
            subsection_content = '\\n'.join(subsection_lines).strip()
            
            if not subsection_content:
                continue
            
            # Create chunk for subsection
            chunk = self._create_chunk(
                subsection_content,
                document,
                base_chunk_index + len(chunks),
                {
                    'section_type': subsection['type'],
                    'section_title': subsection['text'],
                    'section_level': subsection['level'],
                    'parent_section': parent_section['text'],
                    'parent_level': parent_section['level'],
                    'is_subsection': True,
                }
            )
            
            # If still too large, recursively split
            if len(subsection_content) > self.config.chunk_size:
                sub_chunks = self._split_large_section(
                    subsection_content, 
                    subsection, 
                    document, 
                    base_chunk_index + len(chunks)
                )
                chunks.extend(sub_chunks)
            else:
                chunks.append(chunk)
        
        return chunks
    
    def _split_by_paragraphs(
        self, 
        content: str, 
        section_info: Dict, 
        document: Document, 
        base_chunk_index: int
    ) -> List[Chunk]:
        """Split section by paragraphs when no subsections found."""
        chunks = []
        
        # Split by double newlines (paragraphs)
        paragraphs = [p.strip() for p in content.split('\\n\\n') if p.strip()]
        
        current_chunk_content = []
        current_length = 0
        
        for paragraph in paragraphs:
            paragraph_length = len(paragraph)
            
            # Check if adding this paragraph would exceed chunk size
            if (
                current_length + paragraph_length > self.config.chunk_size 
                and current_chunk_content
            ):
                # Create chunk with current content
                chunk_content = '\\n\\n'.join(current_chunk_content)
                chunk = self._create_chunk(
                    chunk_content,
                    document,
                    base_chunk_index + len(chunks),
                    {
                        'section_type': section_info['type'],
                        'section_title': section_info['text'],
                        'section_level': section_info['level'],
                        'is_section_fragment': True,
                        'fragment_index': len(chunks),
                    }
                )
                chunks.append(chunk)
                
                # Start new chunk
                current_chunk_content = [paragraph]
                current_length = paragraph_length
            else:
                current_chunk_content.append(paragraph)
                current_length += paragraph_length
        
        # Add remaining content
        if current_chunk_content:
            chunk_content = '\\n\\n'.join(current_chunk_content)
            chunk = self._create_chunk(
                chunk_content,
                document,
                base_chunk_index + len(chunks),
                {
                    'section_type': section_info['type'],
                    'section_title': section_info['text'],
                    'section_level': section_info['level'],
                    'is_section_fragment': True,
                    'fragment_index': len(chunks),
                }
            )
            chunks.append(chunk)
        
        return chunks
    
    def _fallback_chunk(self, document: Document) -> List[Chunk]:
        """Fallback to simple chunking when no sections found."""
        # Use recursive chunking as fallback
        from app.ingest.chunkers.recursive import RecursiveTokenChunker
        
        fallback_chunker = RecursiveTokenChunker(self.config)
        chunks = fallback_chunker.chunk(document)
        
        # Add metadata indicating fallback was used
        for chunk in chunks:
            chunk.metadata['used_fallback_chunking'] = True
            chunk.metadata['fallback_reason'] = 'no_sections_detected'
        
        return chunks
    
    def _post_process_chunks(self, chunks: List[Chunk]) -> List[Chunk]:
        """Post-process chunks to handle size and overlap requirements."""
        if not chunks:
            return chunks
        
        processed_chunks = []
        
        for i, chunk in enumerate(chunks):
            # Handle chunks that are still too large
            if len(chunk.content) > self.config.max_chunk_size:
                sub_chunks = self._force_split_chunk(chunk)
                processed_chunks.extend(sub_chunks)
            else:
                processed_chunks.append(chunk)
        
        # Apply overlap between section chunks if configured
        if self.config.chunk_overlap > 0:
            processed_chunks = self._apply_section_overlap(processed_chunks)
        
        return processed_chunks
    
    def _force_split_chunk(self, chunk: Chunk) -> List[Chunk]:
        """Force split a chunk that's too large."""
        sub_chunks = []
        content = chunk.content
        
        # Split by sentences first, then by characters if needed
        sentences = self._split_into_sentences(content)
        
        current_content = []
        current_length = 0
        
        for sentence in sentences:
            sentence_length = len(sentence)
            
            if current_length + sentence_length > self.config.chunk_size and current_content:
                # Create sub-chunk
                sub_content = ' '.join(current_content)
                sub_chunk = Chunk(
                    content=sub_content,
                    source=f"{chunk.source}-{len(sub_chunks)}",
                    metadata={
                        **chunk.metadata,
                        'is_force_split': True,
                        'split_index': len(sub_chunks),
                        'parent_chunk_id': chunk.metadata.get('chunk_id'),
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
            sub_content = ' '.join(current_content)
            sub_chunk = Chunk(
                content=sub_content,
                source=f"{chunk.source}-{len(sub_chunks)}",
                metadata={
                    **chunk.metadata,
                    'is_force_split': True,
                    'split_index': len(sub_chunks),
                    'parent_chunk_id': chunk.metadata.get('chunk_id'),
                }
            )
            sub_chunks.append(sub_chunk)
        
        return sub_chunks
    
    def _split_into_sentences(self, content: str) -> List[str]:
        """Split content into sentences."""
        import re
        sentences = re.split(r'(?<=[.!?])\\s+(?=[A-Z])', content)
        return [s.strip() for s in sentences if s.strip()]
    
    def _apply_section_overlap(self, chunks: List[Chunk]) -> List[Chunk]:
        """Apply overlap between section chunks."""
        if len(chunks) <= 1:
            return chunks
        
        overlapped_chunks = [chunks[0]]  # First chunk has no overlap
        
        for i in range(1, len(chunks)):
            current_chunk = chunks[i]
            prev_chunk = chunks[i - 1]
            
            # Add overlap from previous chunk
            overlap_size = min(self.config.chunk_overlap, len(prev_chunk.content))
            if overlap_size > 0:
                overlap_text = prev_chunk.content[-overlap_size:]
                
                # Only add overlap if chunks are from different sections
                if (
                    prev_chunk.metadata.get('section_title') 
                    != current_chunk.metadata.get('section_title')
                ):
                    new_content = overlap_text + "\\n\\n" + current_chunk.content
                    
                    # Ensure we don't exceed max size
                    if len(new_content) <= self.config.max_chunk_size:
                        new_metadata = current_chunk.metadata.copy()
                        new_metadata['has_section_overlap'] = True
                        new_metadata['overlap_from'] = prev_chunk.metadata.get('section_title')
                        
                        overlapped_chunk = Chunk(
                            content=new_content,
                            source=current_chunk.source,
                            metadata=new_metadata
                        )
                        overlapped_chunks.append(overlapped_chunk)
                        continue
            
            # No overlap added
            overlapped_chunks.append(current_chunk)
        
        return overlapped_chunks