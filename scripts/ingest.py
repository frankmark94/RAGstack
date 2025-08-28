#!/usr/bin/env python3
"""
Document ingestion CLI script.

This script provides a command-line interface for ingesting documents
into the RAGStack system.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import List

from app.config.settings import ChunkerType, settings
from app.ingest.pipeline import ingest_documents, IngestionPipeline, BatchIngestionPipeline
from app.observability.logging import get_logger, set_request_context

logger = get_logger("ragstack.scripts.ingest")


def main():
    """Main entry point for the ingestion script."""
    parser = argparse.ArgumentParser(
        description="Ingest documents into RAGStack",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Ingest a single file
  python -m scripts.ingest --source document.pdf
  
  # Ingest multiple files
  python -m scripts.ingest --source file1.txt file2.md file3.pdf
  
  # Ingest a directory
  python -m scripts.ingest --source /path/to/documents/
  
  # Use specific chunker
  python -m scripts.ingest --source docs/ --chunker semantic
  
  # Batch processing
  python -m scripts.ingest --source docs/ --batch-size 50 --workers 4
  
  # Output results to file
  python -m scripts.ingest --source docs/ --output results.json
        """
    )
    
    # Required arguments
    parser.add_argument(
        "--source", "-s",
        nargs="+",
        required=True,
        help="Source paths to ingest (files or directories)"
    )
    
    # Processing options
    parser.add_argument(
        "--chunker", "-c",
        choices=[ct.value for ct in ChunkerType],
        default=settings.chunker_type.value,
        help=f"Chunking strategy (default: {settings.chunker_type.value})"
    )
    
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=1000,
        help="Target chunk size in characters (default: 1000)"
    )
    
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=200,
        help="Overlap between chunks in characters (default: 200)"
    )
    
    parser.add_argument(
        "--no-preprocessing",
        action="store_true",
        help="Disable text preprocessing"
    )
    
    parser.add_argument(
        "--semantic-dedup",
        action="store_true",
        help="Enable semantic deduplication"
    )
    
    # Batch processing options
    parser.add_argument(
        "--batch-size",
        type=int,
        default=0,
        help="Process in batches (0 = no batching)"
    )
    
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of worker threads for batch processing"
    )
    
    # Output options
    parser.add_argument(
        "--output", "-o",
        help="Output file for results (JSON format)"
    )
    
    parser.add_argument(
        "--save-chunks",
        help="Directory to save individual chunk files"
    )
    
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose output"
    )
    
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be processed without actually processing"
    )
    
    args = parser.parse_args()
    
    # Set up logging context
    request_id = set_request_context()
    
    try:
        # Expand sources (handle directories)
        sources = expand_sources(args.source)
        
        if args.dry_run:
            print(f"Would process {len(sources)} sources:")
            for source in sources:
                print(f"  - {source}")
            return
        
        if not sources:
            logger.error("No valid sources found to process")
            sys.exit(1)
        
        logger.info(f"Processing {len(sources)} sources with {args.chunker} chunker")
        
        # Configure chunker type
        chunker_type = ChunkerType(args.chunker)
        
        # Run ingestion
        if args.batch_size > 0:
            result = run_batch_ingestion(
                sources,
                chunker_type,
                args
            )
        else:
            result = run_standard_ingestion(
                sources,
                chunker_type,
                args
            )
        
        # Output results
        print_results(result, args.verbose)
        
        # Save results if requested
        if args.output:
            save_results(result, args.output)
        
        # Save individual chunks if requested
        if args.save_chunks:
            save_chunks(result['chunks'], args.save_chunks)
        
        logger.info("Ingestion completed successfully")
        
    except KeyboardInterrupt:
        logger.warning("Ingestion interrupted by user")
        sys.exit(130)
    except Exception as e:
        logger.error(f"Ingestion failed: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


def expand_sources(source_paths: List[str]) -> List[Path]:
    """Expand source paths, including directory traversal."""
    sources = []
    
    for source_path in source_paths:
        path = Path(source_path)
        
        if not path.exists():
            logger.warning(f"Source does not exist: {source_path}")
            continue
        
        if path.is_file():
            sources.append(path)
        elif path.is_dir():
            # Find all supported files in directory
            supported_extensions = {
                '.txt', '.md', '.markdown', '.html', '.htm',
                '.pdf', '.docx', '.jsonl', '.json'
            }
            
            for file_path in path.rglob('*'):
                if file_path.is_file() and file_path.suffix.lower() in supported_extensions:
                    sources.append(file_path)
        else:
            logger.warning(f"Unknown source type: {source_path}")
    
    return sorted(sources)


def run_standard_ingestion(sources: List[Path], chunker_type: ChunkerType, args) -> dict:
    """Run standard ingestion pipeline."""
    from app.ingest.parsers.base import PreprocessingConfig
    from app.ingest.chunkers.base import ChunkingConfig
    
    # Configure preprocessing
    preprocessing_config = PreprocessingConfig()
    if args.no_preprocessing:
        preprocessing_config.normalize_whitespace = False
        preprocessing_config.detect_language = False
        preprocessing_config.remove_boilerplate = False
        preprocessing_config.enable_deduplication = False
    
    # Configure chunking
    chunking_config = ChunkingConfig(
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )
    
    # Create pipeline
    pipeline = IngestionPipeline(
        chunker_type=chunker_type,
        preprocessing_config=preprocessing_config,
        enable_semantic_dedup=args.semantic_dedup,
    )
    
    # Update chunking config in registry
    chunker = pipeline.preprocessing_pipeline
    
    return pipeline.ingest(sources)


def run_batch_ingestion(sources: List[Path], chunker_type: ChunkerType, args) -> dict:
    """Run batch ingestion pipeline."""
    from app.ingest.parsers.base import PreprocessingConfig
    
    preprocessing_config = PreprocessingConfig()
    if args.no_preprocessing:
        preprocessing_config.normalize_whitespace = False
        preprocessing_config.detect_language = False
        preprocessing_config.remove_boilerplate = False
        preprocessing_config.enable_deduplication = False
    
    pipeline = BatchIngestionPipeline(
        chunker_type=chunker_type,
        preprocessing_config=preprocessing_config,
        enable_semantic_dedup=args.semantic_dedup,
        batch_size=args.batch_size,
        max_workers=args.workers,
    )
    
    return pipeline.ingest_batch(sources)


def print_results(result: dict, verbose: bool = False):
    """Print ingestion results."""
    stats = result['stats']
    
    print("\\n" + "="*50)
    print("INGESTION RESULTS")
    print("="*50)
    
    print(f"Sources processed: {stats.get('processed_sources', stats.get('total_sources', 'N/A'))}")
    if 'failed_sources' in stats and stats['failed_sources'] > 0:
        print(f"Failed sources: {stats['failed_sources']}")
    
    print(f"Documents loaded: {stats['total_documents']}")
    print(f"Chunks generated: {stats['total_chunks']}")
    print(f"Processing time: {stats['processing_time']:.2f} seconds")
    print(f"Throughput: {stats.get('chunks_per_second', 0):.1f} chunks/second")
    
    if verbose and 'source_details' in result:
        print("\\n" + "-"*30)
        print("SOURCE DETAILS")
        print("-"*30)
        
        for source, details in result['source_details'].items():
            print(f"\\n{source}:")
            if details['success']:
                print(f"  Documents: {details['documents_loaded']} -> {details['documents_after_preprocessing']}")
                print(f"  Chunks: {details['chunks_generated']}")
            else:
                print(f"  Error: {details['error']}")
    
    print("\\n" + "="*50)


def save_results(result: dict, output_file: str):
    """Save results to JSON file."""
    # Prepare serializable result
    serializable_result = {
        'stats': result['stats'],
        'source_details': result.get('source_details', {}),
        'pipeline_config': result.get('pipeline_config', {}),
        'chunk_count': len(result['chunks']),
        'chunks': [
            {
                'content': chunk.content,
                'source': chunk.source,
                'metadata': chunk.metadata,
            }
            for chunk in result['chunks']
        ]
    }
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(serializable_result, f, indent=2, ensure_ascii=False)
    
    logger.info(f"Results saved to {output_file}")


def save_chunks(chunks, output_dir: str):
    """Save individual chunks to separate files."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    for i, chunk in enumerate(chunks):
        filename = f"chunk_{i:06d}.txt"
        filepath = output_path / filename
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(f"Source: {chunk.source}\\n")
            f.write(f"Metadata: {json.dumps(chunk.metadata, indent=2)}\\n")
            f.write("\\n" + "="*50 + "\\n")
            f.write(chunk.content)
    
    logger.info(f"Saved {len(chunks)} chunks to {output_dir}")


if __name__ == "__main__":
    main()