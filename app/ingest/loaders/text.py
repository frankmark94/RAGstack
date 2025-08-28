"""Text-based document loaders (TXT, MD)."""

import mimetypes
from pathlib import Path
from typing import Iterator, Union

from app.ingest.loaders.base import BaseLoader, Document
from app.observability.tracing import trace_function


class TextLoader(BaseLoader):
    """Loader for plain text files."""
    
    SUPPORTED_EXTENSIONS = {".txt", ".text", ".log"}
    
    def can_load(self, source: Union[str, Path]) -> bool:
        """Check if this loader can handle the source."""
        path = Path(source)
        if not path.exists() or not path.is_file():
            return False
        
        extension = path.suffix.lower()
        if extension in self.SUPPORTED_EXTENSIONS:
            return True
        
        # Check MIME type for files without extensions
        mime_type, _ = mimetypes.guess_type(str(path))
        return mime_type and mime_type.startswith("text/")
    
    @trace_function("load_text_file", "ingestion")
    def load(self, source: Union[str, Path]) -> Iterator[Document]:
        """Load text documents."""
        path = Path(source)
        
        if not self._check_file_size(path):
            return
        
        try:
            with open(path, "r", encoding=self.config.encoding, errors="replace") as f:
                content = f.read()
            
            if self.config.skip_empty and not content.strip():
                self.logger.debug(f"Skipping empty file: {path}")
                return
            
            metadata = self._extract_basic_metadata(path)
            
            yield Document(
                content=content,
                source=str(path),
                metadata=metadata
            )
            
        except Exception as e:
            self.logger.error(f"Error loading text file {path}: {e}")
            raise


class MarkdownLoader(BaseLoader):
    """Loader for Markdown files."""
    
    SUPPORTED_EXTENSIONS = {".md", ".markdown", ".mdown", ".mkd"}
    
    def can_load(self, source: Union[str, Path]) -> bool:
        """Check if this loader can handle the source."""
        path = Path(source)
        return (
            path.exists() 
            and path.is_file() 
            and path.suffix.lower() in self.SUPPORTED_EXTENSIONS
        )
    
    @trace_function("load_markdown_file", "ingestion")
    def load(self, source: Union[str, Path]) -> Iterator[Document]:
        """Load Markdown documents."""
        path = Path(source)
        
        if not self._check_file_size(path):
            return
        
        try:
            with open(path, "r", encoding=self.config.encoding, errors="replace") as f:
                content = f.read()
            
            if self.config.skip_empty and not content.strip():
                self.logger.debug(f"Skipping empty file: {path}")
                return
            
            metadata = self._extract_basic_metadata(path)
            metadata.update({
                "document_type": "markdown",
                "has_frontmatter": content.startswith("---"),
            })
            
            # Extract frontmatter if present
            if content.startswith("---"):
                parts = content.split("---", 2)
                if len(parts) >= 3:
                    frontmatter = parts[1].strip()
                    content = parts[2].strip()
                    metadata["frontmatter"] = frontmatter
                    
                    # Parse simple YAML frontmatter
                    try:
                        import yaml
                        fm_data = yaml.safe_load(frontmatter)
                        if isinstance(fm_data, dict):
                            metadata.update({f"fm_{k}": v for k, v in fm_data.items()})
                    except ImportError:
                        pass  # YAML not available
                    except Exception as e:
                        self.logger.debug(f"Error parsing frontmatter in {path}: {e}")
            
            yield Document(
                content=content,
                source=str(path),
                metadata=metadata
            )
            
        except Exception as e:
            self.logger.error(f"Error loading Markdown file {path}: {e}")
            raise


class JSONLLoader(BaseLoader):
    """Loader for JSONL (JSON Lines) files."""
    
    SUPPORTED_EXTENSIONS = {".jsonl", ".ndjson", ".jsonlines"}
    
    def can_load(self, source: Union[str, Path]) -> bool:
        """Check if this loader can handle the source."""
        path = Path(source)
        return (
            path.exists() 
            and path.is_file() 
            and path.suffix.lower() in self.SUPPORTED_EXTENSIONS
        )
    
    @trace_function("load_jsonl_file", "ingestion")
    def load(self, source: Union[str, Path]) -> Iterator[Document]:
        """Load JSONL documents."""
        import json
        
        path = Path(source)
        
        if not self._check_file_size(path):
            return
        
        try:
            with open(path, "r", encoding=self.config.encoding, errors="replace") as f:
                base_metadata = self._extract_basic_metadata(path)
                
                for line_num, line in enumerate(f, 1):
                    line = line.strip()
                    if not line:
                        continue
                    
                    try:
                        data = json.loads(line)
                        
                        # Extract content field
                        content = None
                        for field in ["content", "text", "body", "message"]:
                            if field in data and isinstance(data[field], str):
                                content = data[field]
                                break
                        
                        if not content:
                            self.logger.warning(
                                f"No content field found in line {line_num} of {path}"
                            )
                            continue
                        
                        if self.config.skip_empty and not content.strip():
                            continue
                        
                        metadata = base_metadata.copy()
                        metadata.update({
                            "document_type": "jsonl",
                            "line_number": line_num,
                            "original_data": data,
                        })
                        
                        # Add other fields as metadata
                        for key, value in data.items():
                            if key != field and isinstance(value, (str, int, float, bool)):
                                metadata[f"jsonl_{key}"] = value
                        
                        yield Document(
                            content=content,
                            source=f"{path}:{line_num}",
                            metadata=metadata
                        )
                        
                    except json.JSONDecodeError as e:
                        self.logger.warning(f"Invalid JSON on line {line_num} in {path}: {e}")
                        continue
                    except Exception as e:
                        self.logger.error(f"Error processing line {line_num} in {path}: {e}")
                        continue
            
        except Exception as e:
            self.logger.error(f"Error loading JSONL file {path}: {e}")
            raise