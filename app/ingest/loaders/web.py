"""Web-based document loaders (HTML, web crawling)."""

import re
import time
from pathlib import Path
from typing import Iterator, List, Optional, Set, Union
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup

from app.config.settings import settings
from app.ingest.loaders.base import BaseLoader, Document
from app.observability.tracing import trace_function


class HTMLLoader(BaseLoader):
    """Loader for HTML files."""
    
    SUPPORTED_EXTENSIONS = {".html", ".htm"}
    
    def can_load(self, source: Union[str, Path]) -> bool:
        """Check if this loader can handle the source."""
        if isinstance(source, str) and source.startswith(("http://", "https://")):
            return True
        
        path = Path(source)
        return (
            path.exists() 
            and path.is_file() 
            and path.suffix.lower() in self.SUPPORTED_EXTENSIONS
        )
    
    @trace_function("load_html_file", "ingestion")
    def load(self, source: Union[str, Path]) -> Iterator[Document]:
        """Load HTML documents."""
        try:
            import html2text
        except ImportError:
            self.logger.error("html2text is required. Install with: pip install html2text")
            raise
        
        if isinstance(source, str) and source.startswith(("http://", "https://")):
            yield from self._load_from_url(source)
        else:
            yield from self._load_from_file(Path(source))
    
    def _load_from_file(self, path: Path) -> Iterator[Document]:
        """Load HTML from local file."""
        if not self._check_file_size(path):
            return
        
        try:
            with open(path, "r", encoding=self.config.encoding, errors="replace") as f:
                html_content = f.read()
            
            if self.config.skip_empty and not html_content.strip():
                return
            
            metadata = self._extract_basic_metadata(path)
            metadata["document_type"] = "html"
            
            yield from self._process_html(html_content, str(path), metadata)
            
        except Exception as e:
            self.logger.error(f"Error loading HTML file {path}: {e}")
            raise
    
    def _load_from_url(self, url: str) -> Iterator[Document]:
        """Load HTML from URL."""
        try:
            with httpx.Client(timeout=30.0) as client:
                response = client.get(url)
                response.raise_for_status()
                
                html_content = response.text
                
                metadata = {
                    "source_url": url,
                    "document_type": "html",
                    "status_code": response.status_code,
                    "content_type": response.headers.get("content-type", ""),
                    "loaded_at": time.time(),
                }
                
                yield from self._process_html(html_content, url, metadata)
                
        except Exception as e:
            self.logger.error(f"Error loading HTML from URL {url}: {e}")
            raise
    
    def _process_html(self, html_content: str, source: str, base_metadata: dict) -> Iterator[Document]:
        """Process HTML content and extract text."""
        import html2text
        
        try:
            # Parse with BeautifulSoup for metadata extraction
            soup = BeautifulSoup(html_content, "html.parser")
            
            # Extract metadata from HTML
            metadata = base_metadata.copy()
            
            if soup.title:
                metadata["title"] = soup.title.get_text().strip()
            
            # Extract meta tags
            meta_description = soup.find("meta", attrs={"name": "description"})
            if meta_description and meta_description.get("content"):
                metadata["description"] = meta_description["content"]
            
            meta_author = soup.find("meta", attrs={"name": "author"})
            if meta_author and meta_author.get("content"):
                metadata["author"] = meta_author["content"]
            
            meta_keywords = soup.find("meta", attrs={"name": "keywords"})
            if meta_keywords and meta_keywords.get("content"):
                metadata["keywords"] = meta_keywords["content"]
            
            # Convert to markdown-like text
            h = html2text.HTML2Text()
            h.ignore_links = False
            h.ignore_images = False
            h.body_width = 0  # Don't wrap lines
            
            text_content = h.handle(html_content)
            
            if self.config.skip_empty and not text_content.strip():
                return
            
            yield Document(
                content=text_content,
                source=source,
                metadata=metadata
            )
            
        except Exception as e:
            self.logger.error(f"Error processing HTML content from {source}: {e}")
            raise


class WebCrawler(BaseLoader):
    """Web crawler for extracting documents from websites."""
    
    def __init__(self, config=None, max_depth: int = 2, max_pages: int = 100, delay: float = 1.0):
        super().__init__(config)
        self.max_depth = max_depth
        self.max_pages = max_pages
        self.delay = delay
        self.visited: Set[str] = set()
        self.to_visit: List[tuple] = []  # (url, depth)
        self.html_loader = HTMLLoader(config)
    
    def can_load(self, source: Union[str, Path]) -> bool:
        """Check if this loader can handle the source."""
        return isinstance(source, str) and source.startswith(("http://", "https://"))
    
    @trace_function("crawl_website", "ingestion")
    def load(self, source: Union[str, Path]) -> Iterator[Document]:
        """Crawl website starting from the given URL."""
        if not isinstance(source, str):
            return
        
        start_url = source
        
        # Check against allowed domains
        if settings.security.allowed_domains:
            domain = urlparse(start_url).netloc
            if not any(domain.endswith(allowed) for allowed in settings.security.allowed_domains):
                self.logger.error(f"Domain not in allowlist: {domain}")
                return
        
        self.visited.clear()
        self.to_visit = [(start_url, 0)]
        
        with httpx.Client(timeout=30.0) as client:
            while self.to_visit and len(self.visited) < self.max_pages:
                url, depth = self.to_visit.pop(0)
                
                if url in self.visited or depth > self.max_depth:
                    continue
                
                try:
                    self.logger.info(f"Crawling {url} (depth: {depth})")
                    
                    response = client.get(url)
                    response.raise_for_status()
                    
                    self.visited.add(url)
                    
                    # Extract document
                    html_content = response.text
                    metadata = {
                        "source_url": url,
                        "document_type": "html",
                        "crawl_depth": depth,
                        "status_code": response.status_code,
                        "content_type": response.headers.get("content-type", ""),
                    }
                    
                    yield from self.html_loader._process_html(html_content, url, metadata)
                    
                    # Extract links for further crawling
                    if depth < self.max_depth:
                        soup = BeautifulSoup(html_content, "html.parser")
                        for link in soup.find_all("a", href=True):
                            href = link["href"]
                            absolute_url = urljoin(url, href)
                            
                            # Filter internal links only
                            if (
                                self._is_same_domain(start_url, absolute_url)
                                and absolute_url not in self.visited
                                and self._is_valid_url(absolute_url)
                            ):
                                self.to_visit.append((absolute_url, depth + 1))
                    
                    # Respect rate limiting
                    if self.delay > 0:
                        time.sleep(self.delay)
                
                except Exception as e:
                    self.logger.warning(f"Error crawling {url}: {e}")
                    continue
    
    def _is_same_domain(self, base_url: str, url: str) -> bool:
        """Check if URL is from the same domain."""
        base_domain = urlparse(base_url).netloc
        url_domain = urlparse(url).netloc
        return base_domain == url_domain
    
    def _is_valid_url(self, url: str) -> bool:
        """Check if URL should be crawled."""
        # Skip common non-content URLs
        skip_patterns = [
            r"\\.(pdf|doc|docx|xls|xlsx|ppt|pptx|zip|rar|tar|gz)$",
            r"mailto:",
            r"javascript:",
            r"#",
            r"\\.(jpg|jpeg|png|gif|bmp|svg|ico)$",
            r"\\.(css|js)$",
        ]
        
        url_lower = url.lower()
        for pattern in skip_patterns:
            if re.search(pattern, url_lower):
                return False
        
        return True


class DOCXLoader(BaseLoader):
    """Loader for Microsoft Word documents."""
    
    SUPPORTED_EXTENSIONS = {".docx"}
    
    def can_load(self, source: Union[str, Path]) -> bool:
        """Check if this loader can handle the source."""
        path = Path(source)
        return (
            path.exists() 
            and path.is_file() 
            and path.suffix.lower() in self.SUPPORTED_EXTENSIONS
        )
    
    @trace_function("load_docx_file", "ingestion")
    def load(self, source: Union[str, Path]) -> Iterator[Document]:
        """Load DOCX documents."""
        try:
            from docx import Document as DocxDocument
        except ImportError:
            self.logger.error("python-docx is required. Install with: pip install python-docx")
            raise
        
        path = Path(source)
        
        if not self._check_file_size(path):
            return
        
        try:
            doc = DocxDocument(str(path))
            
            # Extract text from paragraphs
            paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
            content = "\\n\\n".join(paragraphs)
            
            if self.config.skip_empty and not content.strip():
                return
            
            metadata = self._extract_basic_metadata(path)
            metadata["document_type"] = "docx"
            
            # Extract document properties
            if doc.core_properties:
                props = doc.core_properties
                if props.title:
                    metadata["title"] = props.title
                if props.author:
                    metadata["author"] = props.author
                if props.subject:
                    metadata["subject"] = props.subject
                if props.created:
                    metadata["docx_created"] = props.created.isoformat()
                if props.modified:
                    metadata["docx_modified"] = props.modified.isoformat()
            
            metadata["paragraph_count"] = len(paragraphs)
            
            yield Document(
                content=content,
                source=str(path),
                metadata=metadata
            )
            
        except Exception as e:
            self.logger.error(f"Error loading DOCX file {path}: {e}")
            raise