.PHONY: help install dev-install test lint format typecheck clean run ingest index query eval profile docker-build docker-run

# Default Python and Poetry commands
PYTHON := python3.11
POETRY := poetry
PORT := 8000

help:  ## Show this help message
	@echo "RAGStack - Production-ready RAG Pipeline"
	@echo ""
	@echo "Available targets:"
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}'

install:  ## Install production dependencies
	$(POETRY) install --only=main

dev-install:  ## Install all dependencies including dev tools
	$(POETRY) install --with dev,ui
	$(POETRY) run pre-commit install

test:  ## Run tests
	$(POETRY) run pytest

test-unit:  ## Run unit tests only
	$(POETRY) run pytest tests/unit -v

test-integration:  ## Run integration tests only
	$(POETRY) run pytest tests/integration -v

test-cov:  ## Run tests with coverage
	$(POETRY) run pytest --cov=app --cov-report=html --cov-report=term

lint:  ## Run linting
	$(POETRY) run ruff check app tests scripts
	$(POETRY) run black --check app tests scripts
	$(POETRY) run isort --check-only app tests scripts

format:  ## Format code
	$(POETRY) run black app tests scripts
	$(POETRY) run isort app tests scripts
	$(POETRY) run ruff check --fix app tests scripts

typecheck:  ## Run type checking
	$(POETRY) run mypy app

clean:  ## Clean up cache files
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	rm -rf .pytest_cache
	rm -rf .coverage
	rm -rf htmlcov
	rm -rf .mypy_cache
	rm -rf .ruff_cache

run:  ## Run the API server
	$(POETRY) run uvicorn app.api.main:app --host 0.0.0.0 --port $(PORT) --reload

run-prod:  ## Run the API server in production mode
	$(POETRY) run uvicorn app.api.main:app --host 0.0.0.0 --port $(PORT)

ingest-local:  ## Ingest local documents
	$(POETRY) run python -m scripts.ingest --source ./data/sample_docs

index:  ## Build the vector index
	$(POETRY) run python -m scripts.index --rebuild

query:  ## Run a query (usage: make query Q="Your question here")
	$(POETRY) run python -m scripts.query "$(Q)"

query-stream:  ## Run a streaming query (usage: make query-stream Q="Your question here")
	$(POETRY) run python -m scripts.query "$(Q)" --stream

eval:  ## Run evaluations
	$(POETRY) run python -m scripts.eval --dataset ./data/eval/eval_set.yaml

profile:  ## Profile query performance
	$(POETRY) run python -m scripts.profile --queries 100

ui:  ## Run Streamlit UI
	$(POETRY) run streamlit run ui/app.py --server.port 8501

notebook:  ## Start Jupyter notebook server
	$(POETRY) run jupyter notebook notebooks/

# Docker targets
docker-build:  ## Build Docker image
	docker build -t ragstack:latest .

docker-run:  ## Run Docker container
	docker run -p $(PORT):$(PORT) --env-file .env ragstack:latest

docker-compose-up:  ## Start services with docker-compose
	docker-compose up -d

docker-compose-down:  ## Stop services with docker-compose
	docker-compose down

# Development database targets
postgres-start:  ## Start PostgreSQL with pgvector
	docker run --name ragstack-postgres -e POSTGRES_PASSWORD=postgres -e POSTGRES_DB=ragstack -p 5432:5432 -d pgvector/pgvector:pg16

opensearch-start:  ## Start OpenSearch
	docker run --name ragstack-opensearch -p 9200:9200 -p 9600:9600 -e "discovery.type=single-node" -e "plugins.security.disabled=true" -d opensearchproject/opensearch:latest

qdrant-start:  ## Start Qdrant
	docker run --name ragstack-qdrant -p 6333:6333 -d qdrant/qdrant

chroma-start:  ## Start Chroma
	docker run --name ragstack-chroma -p 8000:8000 -d chromadb/chroma

redis-start:  ## Start Redis
	docker run --name ragstack-redis -p 6379:6379 -d redis:alpine

# Stop development databases
dbs-stop:  ## Stop all development databases
	docker stop ragstack-postgres ragstack-opensearch ragstack-qdrant ragstack-chroma ragstack-redis || true
	docker rm ragstack-postgres ragstack-opensearch ragstack-qdrant ragstack-chroma ragstack-redis || true

# Environment setup
env-template:  ## Create .env template file
	@echo "Creating .env template..."
	@cat > .env.template << 'EOF'
	# RAGStack Configuration Template
	# Copy this file to .env and fill in your values
	
	# API Configuration
	RAG_HOST=0.0.0.0
	RAG_PORT=8000
	RAG_DEBUG=false
	RAG_ENVIRONMENT=development
	
	# Provider Selection
	RAG_MODEL_PROVIDER=openai
	RAG_EMBEDDINGS_PROVIDER=openai
	RAG_VECTOR_STORE=chroma
	RAG_CHUNKER_TYPE=strategic_recursive
	RAG_RERANKER_TYPE=none
	RAG_CACHE_TYPE=local
	RAG_OBSERVABILITY_TYPE=none
	
	# OpenAI Configuration
	RAG_OPENAI__API_KEY=your_openai_api_key_here
	RAG_OPENAI__EMBEDDING_MODEL=text-embedding-3-large
	RAG_OPENAI__CHAT_MODEL=gpt-4-turbo-preview
	
	# Anthropic Configuration
	RAG_ANTHROPIC__API_KEY=your_anthropic_api_key_here
	
	# Vector Store Configuration (adjust based on your choice)
	RAG_CHROMA__PERSIST_DIRECTORY=./chroma_db
	RAG_OPENSEARCH__HOST=localhost
	RAG_OPENSEARCH__PORT=9200
	RAG_POSTGRES__HOST=localhost
	RAG_POSTGRES__PORT=5432
	RAG_POSTGRES__DATABASE=ragstack
	RAG_POSTGRES__USERNAME=postgres
	RAG_POSTGRES__PASSWORD=postgres
	
	# Redis Configuration
	RAG_REDIS__HOST=localhost
	RAG_REDIS__PORT=6379
	
	# Security
	RAG_SECURITY__API_KEYS=["your-api-key-here"]
	RAG_SECURITY__ENABLE_PII_DETECTION=true
	RAG_SECURITY__ENABLE_PROMPT_INJECTION_DETECTION=true
	
	# Retrieval Configuration
	RAG_RETRIEVAL__TOP_K=10
	RAG_RETRIEVAL__MAX_CONTEXT_TOKENS=4000
	RAG_RETRIEVAL__USE_HYBRID=true
	RAG_RETRIEVAL__USE_MULTI_QUERY=true
	RAG_RETRIEVAL__USE_HYDE=false
	EOF
	@echo ".env template created successfully!"

# Setup targets
setup:  ## Complete setup for development
	make dev-install
	make env-template
	@echo ""
	@echo "Setup complete! Next steps:"
	@echo "1. Copy .env.template to .env and fill in your API keys"
	@echo "2. Start a vector database: make chroma-start (or postgres-start, etc.)"
	@echo "3. Ingest some documents: make ingest-local"
	@echo "4. Build the index: make index"
	@echo "5. Start the server: make run"