# RAGStack: Production-Ready RAG Pipeline

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Poetry](https://img.shields.io/badge/dependency%20management-poetry-blue.svg)](https://python-poetry.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A comprehensive, production-ready Retrieval Augmented Generation (RAG) pipeline with strong modularity, extensive testing, and enterprise-grade features.

## 🚀 Features

- **📄 Document Ingestion**: Support for PDF, Markdown, HTML, DOCX, JSONL, and web crawling
- **🔧 Advanced Preprocessing**: Text normalization, language detection, deduplication, boilerplate removal
- **✂️ Strategic Chunking**: Multiple chunking strategies with semantic awareness
- **🔍 Vector Embeddings**: Pluggable embedding providers (OpenAI, SentenceTransformers, Cohere, Voyage)
- **🗄️ Vector Stores**: Support for OpenSearch, pgvector, Qdrant, Pinecone, and Chroma
- **🔀 Hybrid Search**: Dense + sparse (BM25) search with learnable fusion
- **🎯 Advanced Retrieval**: Multi-query, HyDE, RAG-Fusion, conversational context
- **📊 Reranking**: Cross-encoder rerankers with score calibration
- **🤖 LLM Integration**: OpenAI, Anthropic, Azure OpenAI, and local vLLM support
- **⚡ Streaming**: Real-time token streaming via Server-Sent Events
- **📈 Observability**: Structured logging, metrics, and distributed tracing
- **🔒 Security**: Prompt injection detection, PII redaction, API key authentication
- **📋 Evaluation**: RAGAS integration with automated regression testing
- **🎨 UI Demo**: Streamlit chat interface with advanced debugging

## 🏗️ Architecture

```mermaid
graph TB
    A[Documents] --> B[Document Loaders]
    B --> C[Preprocessing Pipeline]
    C --> D[Chunking Strategies]
    D --> E[Embedding Models]
    E --> F[Vector Stores]
    
    G[User Query] --> H[Query Processing]
    H --> I[Retrieval Strategies]
    I --> F
    F --> J[Reranking]
    J --> K[Context Assembly]
    K --> L[LLM Generation]
    L --> M[Streaming Response]
    
    N[Observability] --> O[Logging]
    N --> P[Metrics]
    N --> Q[Tracing]
    
    subgraph "Core Components"
        B
        C
        D
        E
        F
        I
        J
        L
    end
    
    subgraph "Monitoring"
        O
        P
        Q
    end
```

## 📦 Installation

### Prerequisites

- Python 3.11+
- Poetry for dependency management

### Quick Setup

```bash
# Clone the repository
git clone https://github.com/your-org/ragstack.git
cd ragstack

# Install dependencies and setup development environment
make setup

# Copy and configure environment variables
cp .env.template .env
# Edit .env with your API keys and configuration
```

### Manual Installation

```bash
# Install Poetry (if not already installed)
curl -sSL https://install.python-poetry.org | python3 -

# Install dependencies
poetry install --with dev,ui

# Install pre-commit hooks
poetry run pre-commit install

# Create environment file
make env-template
```

## 🚀 Quick Start

### 1. Start a Vector Database

Choose one of the supported vector databases:

```bash
# Option 1: Chroma (easiest for development)
make chroma-start

# Option 2: PostgreSQL with pgvector
make postgres-start

# Option 3: OpenSearch
make opensearch-start

# Option 4: Qdrant
make qdrant-start
```

### 2. Configure Environment

Edit your `.env` file with the appropriate settings:

```env
# Basic configuration
RAG_VECTOR_STORE=chroma
RAG_EMBEDDINGS_PROVIDER=openai
RAG_MODEL_PROVIDER=openai

# API Keys
RAG_OPENAI__API_KEY=your_openai_api_key_here

# Vector store configuration
RAG_CHROMA__PERSIST_DIRECTORY=./chroma_db
```

### 3. Ingest Documents

```bash
# Ingest sample documents
make ingest-local

# Or ingest custom documents
poetry run python -m scripts.ingest --source /path/to/your/documents

# Or ingest from a URL
poetry run python -m scripts.ingest --source https://example.com/page
```

### 4. Build Vector Index

```bash
make index
```

### 5. Start the API Server

```bash
make run
```

### 6. Query Your Documents

```bash
# Simple query
make query Q="What is RAG?"

# Streaming query
make query-stream Q="Explain vector databases"

# Or use the API directly
curl -X POST "http://localhost:8000/query/answer" \\
     -H "Content-Type: application/json" \\
     -d '{"query": "What is RAG?", "top_k": 5}'
```

### 7. Launch UI Demo

```bash
make ui
# Open http://localhost:8501 in your browser
```

## 📋 Configuration

RAGStack uses environment variables for configuration. Key settings include:

### Core Settings
```env
RAG_MODEL_PROVIDER=openai|anthropic|azure_openai|vllm
RAG_EMBEDDINGS_PROVIDER=openai|sbert|cohere|voyage
RAG_VECTOR_STORE=opensearch|pgvector|qdrant|pinecone|chroma
RAG_CHUNKER_TYPE=strategic_recursive|sentence_window|semantic|auto_merge
```

### Provider Configuration
```env
# OpenAI
RAG_OPENAI__API_KEY=sk-...
RAG_OPENAI__EMBEDDING_MODEL=text-embedding-3-large
RAG_OPENAI__CHAT_MODEL=gpt-4-turbo-preview

# Anthropic
RAG_ANTHROPIC__API_KEY=sk-ant-...
RAG_ANTHROPIC__MODEL=claude-3-opus-20240229

# Vector Store Examples
RAG_CHROMA__PERSIST_DIRECTORY=./chroma_db
RAG_OPENSEARCH__HOST=localhost
RAG_OPENSEARCH__PORT=9200
RAG_POSTGRES__HOST=localhost
RAG_POSTGRES__DATABASE=ragstack
```

### Advanced Features
```env
# Retrieval Configuration
RAG_RETRIEVAL__USE_HYBRID=true
RAG_RETRIEVAL__USE_MULTI_QUERY=true
RAG_RETRIEVAL__USE_HYDE=false
RAG_RETRIEVAL__TOP_K=10
RAG_RETRIEVAL__MAX_CONTEXT_TOKENS=4000

# Security
RAG_SECURITY__ENABLE_PII_DETECTION=true
RAG_SECURITY__ENABLE_PROMPT_INJECTION_DETECTION=true
RAG_SECURITY__API_KEYS=["your-api-key-here"]

# Observability
RAG_OBSERVABILITY_TYPE=langfuse
RAG_OBSERVABILITY__LANGFUSE_PUBLIC_KEY=pk-...
RAG_OBSERVABILITY__LANGFUSE_SECRET_KEY=sk-...
```

## 🔧 Usage Examples

### Document Ingestion

```python
from app.ingest.pipeline import ingest_documents
from app.config.settings import ChunkerType

# Simple ingestion
result = ingest_documents(
    sources=["document.pdf", "https://example.com"],
    chunker_type=ChunkerType.STRATEGIC_RECURSIVE,
    enable_preprocessing=True
)

print(f"Generated {len(result['chunks'])} chunks")
```

### Custom Chunking

```python
from app.ingest.chunkers import SemanticChunker
from app.ingest.chunkers.base import ChunkingConfig

# Custom semantic chunking
config = ChunkingConfig(
    chunk_size=800,
    chunk_overlap=100,
    semantic_threshold=0.75
)

chunker = SemanticChunker(config)
chunks = chunker.chunk(document)
```

### Advanced Retrieval

```python
from app.retrieval.hybrid import HybridRetriever

retriever = HybridRetriever(
    vector_store=vector_store,
    sparse_retriever=bm25_retriever,
    fusion_strategy="rrf"
)

results = await retriever.retrieve(
    query="What is machine learning?",
    top_k=10,
    filters={"document_type": "research_paper"}
)
```

## 🧪 Testing

Run the comprehensive test suite:

```bash
# Run all tests
make test

# Run unit tests only
make test-unit

# Run with coverage
make test-cov

# Run integration tests
make test-integration
```

## 📊 Evaluation

Run automated evaluations:

```bash
# Run evaluation suite
make eval

# Custom evaluation dataset
poetry run python -m scripts.eval --dataset custom_eval.yaml
```

## 🔍 API Endpoints

### Core Endpoints

- `POST /ingest/load` - Ingest documents
- `POST /index/build` - Build vector index
- `POST /query/answer` - Query with response
- `GET /query/stream` - Streaming query endpoint
- `GET /healthz` - Health check

### Example API Usage

```bash
# Ingest documents
curl -X POST "http://localhost:8000/ingest/load" \\
     -H "Content-Type: application/json" \\
     -d '{
       "sources": ["/path/to/doc.pdf"],
       "chunker": "strategic_recursive",
       "preprocessing": true
     }'

# Query with streaming
curl -X POST "http://localhost:8000/query/answer" \\
     -H "Content-Type: application/json" \\
     -d '{
       "query": "Explain RAG systems",
       "top_k": 5,
       "stream": true,
       "use_reranker": true
     }'
```

## 🚢 Deployment

### Docker

```bash
# Build image
make docker-build

# Run with docker-compose
make docker-compose-up
```

### Production Deployment

1. **Environment Configuration**: Set production environment variables
2. **Database Setup**: Configure your chosen vector database
3. **API Deployment**: Deploy using your preferred orchestration platform
4. **Monitoring**: Configure observability stack (Langfuse, Grafana, etc.)

## 📈 Monitoring & Observability

RAGStack includes comprehensive observability:

- **Structured Logging**: JSON logs with request tracing
- **Metrics Collection**: Ingestion, retrieval, and generation metrics
- **Distributed Tracing**: Langfuse and OpenTelemetry support
- **Health Checks**: Service health and dependency monitoring

### Grafana Dashboard

Import the provided dashboard:

```bash
# Dashboard configuration available in monitoring/grafana-dashboard.json
```

## 🔒 Security Features

- **Prompt Injection Detection**: Heuristic and LLM-based detection
- **PII Redaction**: Automatic removal of sensitive information
- **API Authentication**: Key-based authentication
- **Source Validation**: Allowlist for web crawling
- **Content Filtering**: Configurable content restrictions

## 🧩 Extensibility

RAGStack is designed for extensibility:

### Custom Document Loaders

```python
from app.ingest.loaders.base import BaseLoader

class CustomLoader(BaseLoader):
    def load(self, source):
        # Your custom loading logic
        yield Document(content=content, source=source)
    
    def can_load(self, source):
        return source.endswith('.custom')

# Register your loader
loader_registry.register(CustomLoader())
```

### Custom Chunking Strategies

```python
from app.ingest.chunkers.base import BaseChunker

class CustomChunker(BaseChunker):
    def chunk(self, document):
        # Your custom chunking logic
        return chunks
```

### Custom Embedding Providers

```python
from app.index.embeddings.base import BaseEmbeddingProvider

class CustomEmbeddingProvider(BaseEmbeddingProvider):
    async def embed_texts(self, texts):
        # Your embedding logic
        return embeddings
```

## 🤝 Contributing

We welcome contributions! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

1. Fork the repository
2. Create a feature branch
3. Add tests for your changes
4. Ensure all tests pass
5. Submit a pull request

## 📚 Documentation

- [API Reference](docs/api.md)
- [Configuration Guide](docs/configuration.md)
- [Deployment Guide](docs/deployment.md)
- [Development Setup](docs/development.md)
- [Architecture Deep Dive](docs/architecture.md)

## 🗺️ Roadmap

### Completed ✅
- [x] Core ingestion pipeline
- [x] Multiple chunking strategies
- [x] Vector store adapters
- [x] Basic retrieval and generation
- [x] Observability infrastructure

### In Progress 🚧
- [ ] Advanced retrieval strategies (HyDE, RAG-Fusion)
- [ ] Reranking implementation
- [ ] Complete API endpoints
- [ ] Evaluation framework

### Planned 📋
- [ ] Agentic retrieval with tool integration
- [ ] Learning-to-rank optimization
- [ ] Advanced UI with debugging features
- [ ] Multi-modal support (images, audio)
- [ ] Federated search across multiple sources

## 🐛 Troubleshooting

### Common Issues

**Import Errors**: Ensure all dependencies are installed with `poetry install --with dev,ui`

**Vector Database Connection**: Check that your chosen vector database is running and accessible

**API Key Issues**: Verify your API keys are correctly set in the `.env` file

**Memory Issues**: Adjust batch sizes and worker counts for large document collections

### Getting Help

- Check the [Issues](https://github.com/your-org/ragstack/issues) page
- Join our [Discord community](https://discord.gg/ragstack)
- Read the [Documentation](https://docs.ragstack.dev)

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [LangChain](https://langchain.com) for inspiration
- [Sentence Transformers](https://sbert.net) for embedding models
- [FastAPI](https://fastapi.tiangolo.com) for the web framework
- The open-source AI/ML community

---

**Built with ❤️ by the RAGStack team**

For more information, visit [ragstack.dev](https://ragstack.dev)