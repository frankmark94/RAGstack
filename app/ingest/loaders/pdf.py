"""PDF document loader."""

from pathlib import Path
from typing import Iterator, Union

from app.ingest.loaders.base import BaseLoader, Document
from app.observability.tracing import trace_function


class PDFLoader(BaseLoader):
    """Loader for PDF files using PyPDF."""
    
    SUPPORTED_EXTENSIONS = {".pdf"}
    
    def can_load(self, source: Union[str, Path]) -> bool:
        """Check if this loader can handle the source."""
        path = Path(source)
        return (
            path.exists() 
            and path.is_file() 
            and path.suffix.lower() in self.SUPPORTED_EXTENSIONS
        )
    
    @trace_function("load_pdf_file", "ingestion")
    def load(self, source: Union[str, Path]) -> Iterator[Document]:
        """Load PDF documents."""
        try:
            from pypdf import PdfReader
        except ImportError:
            self.logger.error("PyPDF is required for PDF loading. Install with: pip install pypdf")
            raise
        
        path = Path(source)
        
        if not self._check_file_size(path):
            return
        
        try:
            with open(path, "rb") as f:
                reader = PdfReader(f)
                
                base_metadata = self._extract_basic_metadata(path)
                
                # Extract document-level metadata
                doc_metadata = base_metadata.copy()
                doc_metadata.update({
                    "document_type": "pdf",
                    "num_pages": len(reader.pages),
                })
                
                # Add PDF metadata if available
                if reader.metadata:
                    pdf_meta = reader.metadata
                    for key in ["title", "author", "subject", "creator", "producer"]:
                        if hasattr(pdf_meta, key) and getattr(pdf_meta, key):
                            doc_metadata[f"pdf_{key}"] = str(getattr(pdf_meta, key))
                
                # Option 1: Extract all text as one document
                if not getattr(self.config, "split_pages", True):
                    all_text = []
                    for page_num, page in enumerate(reader.pages):
                        try:
                            text = page.extract_text()
                            if text.strip():
                                all_text.append(text)
                        except Exception as e:
                            self.logger.warning(f"Error extracting text from page {page_num + 1} of {path}: {e}")
                    
                    content = "\\n\\n".join(all_text)
                    if content.strip() or not self.config.skip_empty:
                        yield Document(
                            content=content,
                            source=str(path),
                            metadata=doc_metadata
                        )
                
                # Option 2: Extract each page as separate document (default)
                else:
                    for page_num, page in enumerate(reader.pages):
                        try:
                            text = page.extract_text()
                            
                            if self.config.skip_empty and not text.strip():
                                continue
                            
                            page_metadata = doc_metadata.copy()
                            page_metadata.update({
                                "page_number": page_num + 1,
                                "source_page": page_num + 1,
                            })
                            
                            yield Document(
                                content=text,
                                source=f"{path}#page-{page_num + 1}",
                                metadata=page_metadata
                            )
                            
                        except Exception as e:
                            self.logger.warning(f"Error extracting text from page {page_num + 1} of {path}: {e}")
                            continue
            
        except Exception as e:
            self.logger.error(f"Error loading PDF file {path}: {e}")
            raise


class OCRPDFLoader(BaseLoader):
    """PDF loader with OCR support for scanned documents."""
    
    SUPPORTED_EXTENSIONS = {".pdf"}
    
    def can_load(self, source: Union[str, Path]) -> bool:
        """Check if this loader can handle the source."""
        path = Path(source)
        return (
            path.exists() 
            and path.is_file() 
            and path.suffix.lower() in self.SUPPORTED_EXTENSIONS
        )
    
    @trace_function("load_pdf_with_ocr", "ingestion")
    def load(self, source: Union[str, Path]) -> Iterator[Document]:
        """Load PDF documents with OCR fallback."""
        try:
            from pypdf import PdfReader
            import pytesseract
            from PIL import Image
            import fitz  # PyMuPDF for image extraction
        except ImportError as e:
            self.logger.error(f"OCR dependencies missing: {e}. Install with: pip install pytesseract pillow PyMuPDF")
            raise
        
        path = Path(source)
        
        if not self._check_file_size(path):
            return
        
        try:
            # First try regular text extraction
            regular_loader = PDFLoader(self.config)
            documents = list(regular_loader.load(path))
            
            # Check if we got meaningful text
            total_text = "".join(doc.content for doc in documents)
            
            # If text is too sparse, use OCR
            if len(total_text.strip()) < 100:  # Threshold for "sparse text"
                self.logger.info(f"PDF appears to be scanned, using OCR: {path}")
                
                doc = fitz.open(str(path))
                base_metadata = self._extract_basic_metadata(path)
                
                for page_num in range(len(doc)):
                    try:
                        page = doc[page_num]
                        pix = page.get_pixmap()
                        img_data = pix.tobytes("png")
                        img = Image.open(io.BytesIO(img_data))
                        
                        # Extract text using OCR
                        text = pytesseract.image_to_string(img)
                        
                        if self.config.skip_empty and not text.strip():
                            continue
                        
                        metadata = base_metadata.copy()
                        metadata.update({
                            "document_type": "pdf_ocr",
                            "page_number": page_num + 1,
                            "extraction_method": "ocr",
                            "num_pages": len(doc),
                        })
                        
                        yield Document(
                            content=text,
                            source=f"{path}#page-{page_num + 1}",
                            metadata=metadata
                        )
                        
                    except Exception as e:
                        self.logger.warning(f"Error processing page {page_num + 1} with OCR: {e}")
                        continue
                
                doc.close()
            
            else:
                # Use regular extraction results
                yield from documents
            
        except Exception as e:
            self.logger.error(f"Error loading PDF with OCR {path}: {e}")
            raise