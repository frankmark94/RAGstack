"""Document ingestion pipeline orchestration."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from app.config.settings import ChunkerType, settings
from app.ingest.chunkers import chunker_registry
from app.ingest.loaders import loader_registry
from app.ingest.parsers.base import PreprocessingPipeline, PreprocessingConfig
from app.ingest.parsers.text_normalizer import TextNormalizer, LanguageDetector, ContentFilter
from app.ingest.parsers.deduplicator import DocumentDeduplicator, SemanticDeduplicator
from app.observability.logging import get_logger
from app.observability.metrics import RAGMetrics
from app.observability.tracing import trace_function, tracing

logger = get_logger("ragstack.pipeline")


class IngestionPipeline:
    """Complete document ingestion pipeline."""
    
    def __init__(
        self,
        chunker_type: Optional[ChunkerType] = None,
        preprocessing_config: Optional[PreprocessingConfig] = None,
        enable_semantic_dedup: bool = False,
    ):
        self.chunker_type = chunker_type or settings.chunker_type
        self.preprocessing_config = preprocessing_config or PreprocessingConfig()
        self.enable_semantic_dedup = enable_semantic_dedup
        
        # Initialize pipeline components
        self.preprocessing_pipeline = self._build_preprocessing_pipeline()
        
        logger.info(f"Initialized ingestion pipeline with chunker: {self.chunker_type.value}")
    
    def _build_preprocessing_pipeline(self) -> PreprocessingPipeline:
        """Build the preprocessing pipeline with configured processors."""
        pipeline = PreprocessingPipeline(self.preprocessing_config)
        
        # Add processors in order
        if self.preprocessing_config.normalize_whitespace or self.preprocessing_config.fix_encoding:
            pipeline.add_processor(TextNormalizer(self.preprocessing_config))
        
        if self.preprocessing_config.detect_language:
            pipeline.add_processor(LanguageDetector(self.preprocessing_config))
        
        if self.preprocessing_config.remove_boilerplate:
            pipeline.add_processor(ContentFilter(self.preprocessing_config))
        
        if self.preprocessing_config.enable_deduplication:
            if self.enable_semantic_dedup:
                pipeline.add_processor(SemanticDeduplicator(self.preprocessing_config))
            else:
                pipeline.add_processor(DocumentDeduplicator(self.preprocessing_config))
        
        return pipeline
    
    @trace_function("ingest_documents", "ingestion")
    def ingest(
        self, 
        sources: Union[str, Path, List[Union[str, Path]]], 
        **kwargs: Any
    ) -> Dict[str, Any]:
        """Ingest documents from sources through the complete pipeline."""
        import time
        start_time = time.time()
        
        # Normalize sources to list
        if isinstance(sources, (str, Path)):
            sources = [sources]
        
        logger.info(f"Starting ingestion of {len(sources)} sources")
        
        # Track ingestion metrics
        total_documents = 0
        total_chunks = 0
        processed_sources = 0
        failed_sources = 0
        
        all_chunks = []
        processing_stats = {}
        
        for source in sources:
            try:
                with tracing.trace_operation(
                    f"ingest_source", 
                    "ingestion",
                    source=str(source)
                ):
                    # Step 1: Load documents
                    documents = list(loader_registry.load_documents(source))
                    if not documents:
                        logger.warning(f"No documents loaded from source: {source}")
                        continue
                    
                    logger.info(f"Loaded {len(documents)} documents from {source}")
                    total_documents += len(documents)
                    
                    # Step 2: Preprocess documents
                    processed_docs = self.preprocessing_pipeline.process(documents)
                    logger.info(f"Preprocessing: {len(documents)} -> {len(processed_docs)} documents")
                    
                    # Step 3: Chunk documents
                    chunks = chunker_registry.chunk_documents(processed_docs, self.chunker_type)
                    logger.info(f"Generated {len(chunks)} chunks from {len(processed_docs)} documents")
                    
                    total_chunks += len(chunks)
                    all_chunks.extend(chunks)
                    processed_sources += 1
                    
                    # Store processing stats
                    processing_stats[str(source)] = {
                        'documents_loaded': len(documents),
                        'documents_after_preprocessing': len(processed_docs),
                        'chunks_generated': len(chunks),
                        'success': True,
                    }
                    
            except Exception as e:
                logger.error(f"Error processing source {source}: {e}")
                failed_sources += 1
                processing_stats[str(source)] = {
                    'error': str(e),
                    'success': False,
                }
                continue
        
        # Calculate final metrics
        duration = time.time() - start_time
        
        # Track metrics
        RAGMetrics.track_ingestion(
            source_type="mixed",
            document_count=total_documents,
            chunk_count=total_chunks,
            duration=duration,
            success=failed_sources == 0
        )
        
        result = {
            'chunks': all_chunks,
            'stats': {
                'total_sources': len(sources),
                'processed_sources': processed_sources,
                'failed_sources': failed_sources,
                'total_documents': total_documents,
                'total_chunks': total_chunks,
                'processing_time': duration,
                'chunks_per_second': total_chunks / duration if duration > 0 else 0,
            },
            'source_details': processing_stats,
            'pipeline_config': {
                'chunker_type': self.chunker_type.value,
                'preprocessing_enabled': True,
                'semantic_dedup_enabled': self.enable_semantic_dedup,
            }
        }
        
        logger.info(
            f"Ingestion complete: {total_documents} documents -> {total_chunks} chunks "
            f"in {duration:.2f}s ({total_chunks/duration:.1f} chunks/s)"
        )
        
        return result
    
    def ingest_single_document(self, source: Union[str, Path], **kwargs: Any) -> Dict[str, Any]:
        """Ingest a single document source."""
        return self.ingest([source], **kwargs)
    
    def reset_deduplication(self) -> None:
        """Reset deduplication state in preprocessing pipeline."""
        for processor in self.preprocessing_pipeline.processors:
            if hasattr(processor, 'reset'):
                processor.reset()
        logger.info("Reset deduplication state")


class BatchIngestionPipeline(IngestionPipeline):
    """Batch processing pipeline for large-scale ingestion."""
    
    def __init__(
        self,
        chunker_type: Optional[ChunkerType] = None,
        preprocessing_config: Optional[PreprocessingConfig] = None,
        enable_semantic_dedup: bool = False,
        batch_size: int = 100,
        max_workers: int = 4,
    ):
        super().__init__(chunker_type, preprocessing_config, enable_semantic_dedup)
        self.batch_size = batch_size
        self.max_workers = max_workers
    
    @trace_function("batch_ingest", "ingestion")
    def ingest_batch(
        self, 
        sources: List[Union[str, Path]], 
        **kwargs: Any
    ) -> Dict[str, Any]:
        """Process sources in batches with parallel processing."""
        import concurrent.futures
        import time
        
        start_time = time.time()
        logger.info(f"Starting batch ingestion of {len(sources)} sources")
        
        # Split sources into batches
        batches = [
            sources[i:i + self.batch_size] 
            for i in range(0, len(sources), self.batch_size)
        ]
        
        all_results = []
        total_chunks = 0
        total_documents = 0
        
        # Process batches in parallel
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_to_batch = {
                executor.submit(self._process_batch, batch, batch_idx): batch_idx
                for batch_idx, batch in enumerate(batches)
            }
            
            for future in concurrent.futures.as_completed(future_to_batch):
                batch_idx = future_to_batch[future]
                try:
                    result = future.result()
                    all_results.append(result)
                    total_chunks += result['stats']['total_chunks']
                    total_documents += result['stats']['total_documents']
                    
                    logger.info(
                        f"Batch {batch_idx + 1}/{len(batches)} complete: "
                        f"{result['stats']['total_chunks']} chunks"
                    )
                    
                except Exception as e:
                    logger.error(f"Batch {batch_idx} failed: {e}")
        
        duration = time.time() - start_time
        
        # Combine all chunks
        all_chunks = []
        for result in all_results:
            all_chunks.extend(result['chunks'])
        
        # Combined statistics
        combined_result = {
            'chunks': all_chunks,
            'stats': {
                'total_sources': len(sources),
                'total_documents': total_documents,
                'total_chunks': total_chunks,
                'processing_time': duration,
                'batches_processed': len(all_results),
                'chunks_per_second': total_chunks / duration if duration > 0 else 0,
            },
            'batch_results': all_results,
            'pipeline_config': {
                'chunker_type': self.chunker_type.value,
                'batch_size': self.batch_size,
                'max_workers': self.max_workers,
            }
        }
        
        logger.info(
            f"Batch ingestion complete: {total_documents} documents -> "
            f"{total_chunks} chunks in {duration:.2f}s"
        )
        
        return combined_result
    
    def _process_batch(self, batch: List[Union[str, Path]], batch_idx: int) -> Dict[str, Any]:
        """Process a single batch of sources."""
        logger.debug(f"Processing batch {batch_idx} with {len(batch)} sources")
        
        # Use the regular ingest method for the batch
        # Note: Each batch gets its own deduplication state
        batch_pipeline = IngestionPipeline(
            self.chunker_type, 
            self.preprocessing_config, 
            self.enable_semantic_dedup
        )
        
        return batch_pipeline.ingest(batch)


class StreamingIngestionPipeline(IngestionPipeline):
    """Streaming pipeline for real-time document processing."""
    
    def __init__(
        self,
        chunker_type: Optional[ChunkerType] = None,
        preprocessing_config: Optional[PreprocessingConfig] = None,
        enable_semantic_dedup: bool = False,
        callback_fn: Optional[callable] = None,
    ):
        super().__init__(chunker_type, preprocessing_config, enable_semantic_dedup)
        self.callback_fn = callback_fn
    
    @trace_function("stream_ingest", "ingestion")
    def ingest_stream(self, sources: List[Union[str, Path]], **kwargs: Any):
        """Process sources one by one, calling callback for each."""
        logger.info(f"Starting streaming ingestion of {len(sources)} sources")
        
        for i, source in enumerate(sources):
            try:
                logger.debug(f"Processing source {i+1}/{len(sources)}: {source}")
                
                result = self.ingest_single_document(source, **kwargs)
                
                # Call callback if provided
                if self.callback_fn:
                    try:
                        self.callback_fn(source, result)
                    except Exception as e:
                        logger.warning(f"Callback failed for {source}: {e}")
                
                # Yield result for streaming consumption
                yield source, result
                
            except Exception as e:
                logger.error(f"Error in streaming ingestion for {source}: {e}")
                error_result = {
                    'chunks': [],
                    'error': str(e),
                    'stats': {'total_chunks': 0, 'total_documents': 0}
                }
                
                if self.callback_fn:
                    try:
                        self.callback_fn(source, error_result)
                    except Exception:
                        pass
                
                yield source, error_result


# Convenience function for quick ingestion
def ingest_documents(
    sources: Union[str, Path, List[Union[str, Path]]],
    chunker_type: Optional[ChunkerType] = None,
    enable_preprocessing: bool = True,
    enable_semantic_dedup: bool = False,
    **kwargs: Any
) -> Dict[str, Any]:
    """Quick document ingestion with default settings."""
    
    config = PreprocessingConfig() if enable_preprocessing else PreprocessingConfig(
        normalize_whitespace=False,
        detect_language=False,
        remove_boilerplate=False,
        enable_deduplication=False,
    )
    
    pipeline = IngestionPipeline(
        chunker_type=chunker_type,
        preprocessing_config=config,
        enable_semantic_dedup=enable_semantic_dedup,
    )
    
    return pipeline.ingest(sources, **kwargs)