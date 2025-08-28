"""Document loaders for RAGStack."""

from app.ingest.loaders.base import BaseLoader, Document, LoaderConfig, loader_registry
from app.ingest.loaders.pdf import PDFLoader, OCRPDFLoader
from app.ingest.loaders.text import TextLoader, MarkdownLoader, JSONLLoader
from app.ingest.loaders.web import HTMLLoader, WebCrawler, DOCXLoader

# Register all loaders
loader_registry.register(PDFLoader())
loader_registry.register(OCRPDFLoader())
loader_registry.register(DOCXLoader())
loader_registry.register(HTMLLoader())
loader_registry.register(MarkdownLoader())
loader_registry.register(JSONLLoader())
loader_registry.register(TextLoader())

# Web crawler needs to be registered separately due to custom config
def register_web_crawler(max_depth: int = 2, max_pages: int = 100, delay: float = 1.0):
    """Register web crawler with custom configuration."""
    crawler = WebCrawler(max_depth=max_depth, max_pages=max_pages, delay=delay)
    loader_registry.register(crawler)

# Default web crawler
register_web_crawler()

__all__ = [
    "BaseLoader",
    "Document", 
    "LoaderConfig",
    "loader_registry",
    "PDFLoader",
    "OCRPDFLoader",
    "TextLoader",
    "MarkdownLoader", 
    "JSONLLoader",
    "HTMLLoader",
    "WebCrawler",
    "DOCXLoader",
    "register_web_crawler",
]