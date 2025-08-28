"""Text normalization preprocessor."""

import re
import unicodedata
from typing import Optional

from app.ingest.loaders.base import Document
from app.ingest.parsers.base import BasePreprocessor
from app.observability.tracing import trace_function


class TextNormalizer(BasePreprocessor):
    """Normalizes text content in documents."""
    
    def __init__(self, config=None):
        super().__init__(config)
        
        # Compile regex patterns for efficiency
        self._whitespace_pattern = re.compile(r'\\s+')
        self._quote_patterns = [
            (re.compile(r'["""]'), '"'),  # Smart quotes to regular quotes
            (re.compile(r'[''']'), "'"),  # Smart apostrophes to regular apostrophes
        ]
        self._dash_pattern = re.compile(r'[—–−]')  # Em dash, en dash, minus to hyphen
        self._multiple_newlines = re.compile(r'\\n{3,}')
    
    @trace_function("normalize_text", "preprocessing")
    def process(self, document: Document) -> Optional[Document]:
        """Normalize text content."""
        if self.should_skip(document):
            return None
        
        content = document.content
        
        # Fix encoding issues
        if self.config.fix_encoding:
            content = self._fix_encoding(content)
        
        # Normalize Unicode
        content = unicodedata.normalize('NFKC', content)
        
        # Normalize quotes
        if self.config.normalize_quotes:
            for pattern, replacement in self._quote_patterns:
                content = pattern.sub(replacement, content)
        
        # Normalize dashes
        if self.config.normalize_dashes:
            content = self._dash_pattern.sub('-', content)
        
        # Normalize whitespace
        if self.config.normalize_whitespace:
            content = self._normalize_whitespace(content)
        
        # Create new document with normalized content
        new_metadata = document.metadata.copy()
        new_metadata['normalized'] = True
        new_metadata['original_length'] = len(document.content)
        new_metadata['normalized_length'] = len(content)
        
        return Document(
            content=content,
            source=document.source,
            metadata=new_metadata
        )
    
    def _fix_encoding(self, text: str) -> str:
        """Fix common encoding issues."""
        # Common encoding fixes
        fixes = [
            ('â€™', "'"),  # Curly apostrophe
            ('â€œ', '"'),  # Left curly quote  
            ('â€\x9d', '"'),  # Right curly quote
            ('â€"', '—'),  # Em dash
            ('â€"', '–'),  # En dash
            ('Ã¡', 'á'),  # a with accent
            ('Ã©', 'é'),  # e with accent
            ('Ã­', 'í'),  # i with accent
            ('Ã³', 'ó'),  # o with accent
            ('Ãº', 'ú'),  # u with accent
            ('Ã±', 'ñ'),  # n with tilde
            ('Â', ''),     # Remove standalone Â
        ]
        
        for bad, good in fixes:
            text = text.replace(bad, good)
        
        return text
    
    def _normalize_whitespace(self, text: str) -> str:
        """Normalize whitespace in text."""
        # Replace multiple spaces/tabs with single space
        text = self._whitespace_pattern.sub(' ', text)
        
        # Replace multiple newlines with double newline (paragraph break)
        text = self._multiple_newlines.sub('\\n\\n', text)
        
        # Clean up spaces around newlines
        text = re.sub(r' *\\n *', '\\n', text)
        
        # Remove leading/trailing whitespace
        text = text.strip()
        
        return text


class LanguageDetector(BasePreprocessor):
    """Detects document language and filters by allowed languages."""
    
    def __init__(self, config=None):
        super().__init__(config)
        self._detector = None
        self._init_detector()
    
    def _init_detector(self):
        """Initialize language detector."""
        if not self.config.detect_language:
            return
        
        try:
            from langdetect import detect, detect_langs
            self._detect = detect
            self._detect_langs = detect_langs
        except ImportError:
            self.logger.warning("langdetect not installed, language detection disabled")
            self.config.detect_language = False
    
    @trace_function("detect_language", "preprocessing")
    def process(self, document: Document) -> Optional[Document]:
        """Detect language and filter if needed."""
        if self.should_skip(document):
            return None
        
        if not self.config.detect_language:
            return document
        
        try:
            # Detect language with confidence scores
            langs = self._detect_langs(document.content[:1000])  # Use first 1000 chars
            
            if not langs:
                self.logger.debug(f"Could not detect language for: {document.source}")
                return document
            
            primary_lang = langs[0]
            language = primary_lang.lang
            confidence = primary_lang.prob
            
            # Check confidence threshold
            if confidence < self.config.min_language_confidence:
                self.logger.debug(f"Language confidence too low ({confidence:.2f}) for: {document.source}")
                return document if not self.config.allowed_languages else None
            
            # Check allowed languages
            if self.config.allowed_languages and language not in self.config.allowed_languages:
                self.logger.debug(f"Language {language} not allowed for: {document.source}")
                return None
            
            # Add language metadata
            new_metadata = document.metadata.copy()
            new_metadata['detected_language'] = language
            new_metadata['language_confidence'] = confidence
            new_metadata['all_detected_languages'] = [
                {'lang': lang.lang, 'confidence': lang.prob} for lang in langs
            ]
            
            return Document(
                content=document.content,
                source=document.source,
                metadata=new_metadata
            )
            
        except Exception as e:
            self.logger.warning(f"Language detection failed for {document.source}: {e}")
            return document


class ContentFilter(BasePreprocessor):
    """Filters out unwanted content patterns."""
    
    def __init__(self, config=None):
        super().__init__(config)
        self._boilerplate_patterns = [
            # Cookie notices
            re.compile(r'we use cookies|this site uses cookies|cookie policy', re.IGNORECASE),
            # Navigation/UI elements  
            re.compile(r'skip to main content|skip navigation|menu|search|login|register', re.IGNORECASE),
            # Common footers
            re.compile(r'copyright ©|all rights reserved|privacy policy|terms of service', re.IGNORECASE),
            # Social media
            re.compile(r'follow us on|share on facebook|tweet this|like us on', re.IGNORECASE),
            # Advertisements
            re.compile(r'advertisement|sponsored content|ads by|click here', re.IGNORECASE),
        ]
    
    @trace_function("filter_content", "preprocessing")
    def process(self, document: Document) -> Optional[Document]:
        """Filter unwanted content."""
        if self.should_skip(document):
            return None
        
        content = document.content
        original_length = len(content)
        
        # Remove boilerplate if enabled
        if self.config.remove_boilerplate:
            content = self._remove_boilerplate(content)
        
        # Check if too much content was removed
        if len(content) < original_length * 0.3:  # Less than 30% remaining
            self.logger.debug(f"Too much content filtered from: {document.source}")
            return None
        
        # Check final length
        if len(content.strip()) < self.config.min_content_length:
            return None
        
        new_metadata = document.metadata.copy()
        new_metadata['content_filtered'] = True
        new_metadata['original_length'] = original_length
        new_metadata['filtered_length'] = len(content)
        
        return Document(
            content=content,
            source=document.source,
            metadata=new_metadata
        )
    
    def _remove_boilerplate(self, content: str) -> str:
        """Remove boilerplate content."""
        lines = content.split('\\n')
        filtered_lines = []
        
        for line in lines:
            line = line.strip()
            if not line:
                filtered_lines.append('')
                continue
            
            # Check if line matches boilerplate patterns
            is_boilerplate = False
            for pattern in self._boilerplate_patterns:
                if pattern.search(line):
                    is_boilerplate = True
                    break
            
            if not is_boilerplate:
                filtered_lines.append(line)
        
        return '\\n'.join(filtered_lines)