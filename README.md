# Enterprise Knowledge Assistant

A PDF-based Retrieval-Augmented Generation
application built with Python.

## Objective

Build a document question-answering system
that retrieves relevant information from PDF
documents and generates grounded answers.

## Technology Stack

- Python
- PyMuPDF
- LangChain Text Splitters
- OpenAI Embeddings
- Pinecone
- GPT
- FastAPI
- Pydantic
- Pytest

## Initial Dataset

Attention Is All You Need

## Project Status

Project initialization.

## Project Progress

- [x] Git repository initialization
- [x] Python environment setup
- [x] PDF extraction using PyMuPDF
- [x] Page-level metadata preservation
- [x] Recursive document chunking

## Current Chunking Configuration

- Chunk size: 1000 characters
- Chunk overlap: 150 characters
- Length function: len
- Separators: Paragraph, newline, space, character fallback
- Start index: Enabled

## Next Milestone

OpenAI embedding generation using
text-embedding-3-small.

## Milestone 4: Embedding Generation

Implemented OpenAI embedding generation.

### Embedding Configuration

- Model: text-embedding-3-small
- Dimensions: 1536
- Batch size: 100
- API: OpenAI Embeddings API

### Implementation

- Reusable embedding module
- Environment-based API configuration
- Batch embedding generation
- Embedding order preservation
- Dimension validation
- Unit tests using mocked API responses

### Next Milestone

Pinecone vector database integration.


## Milestone 5: Pinecone Integration

Integrated Pinecone as the vector database.

### Index Configuration

- Index: enterprise-knowledge-assistant
- Vector field: embedding
- Dimension: 1536
- Metric: cosine
- Deployment: Managed serverless

### Namespace

attention-is-all-you-need

### Implemented Features

- Pinecone client initialization
- Index creation and existence validation
- Deterministic vector IDs
- Document and metadata preparation
- Batch upsert
- Metadata preservation
- Dense vector similarity search
- Unit tests using mocked Pinecone operations

### Next Milestone

Semantic retrieval implementation.

## Milestone 6: Semantic Retrieval

Implemented semantic retrieval using Pinecone.

### Retrieval Configuration

- Embedding model: text-embedding-3-small
- Embedding dimensions: 1536
- Vector database: Pinecone
- Similarity metric: cosine
- Namespace: attention-is-all-you-need
- Default top_k: 3

### Implemented Features

- User question validation
- Query embedding generation
- Pinecone dense vector search
- Top-k retrieval
- Similarity score extraction
- Source and page metadata preservation
- Structured retrieval results
- Empty-result handling
- Unit tests using mocked dependencies

### Next Milestone

GPT-based answer generation.

## Milestone 7: GPT Answer Generation

Implemented context-grounded answer generation.

### Configuration

- API: OpenAI Responses API
- Model: gpt-6-luna
- Maximum output tokens: 600

### Implemented Features

- Retrieved context construction
- Source reference generation
- System instructions
- Grounded answer generation
- Insufficient-context handling
- Citation mapping
- Invalid citation filtering
- OpenAI client dependency injection
- Unit tests using mocked API responses

### Current Application Capability

The application can:

1. Extract PDF text.
2. Generate text chunks.
3. Generate embeddings.
4. Store vectors in Pinecone.
5. Retrieve relevant chunks.
6. Generate answers using GPT.
7. Return source-page references.

### Next Milestone

FastAPI integration.

## Milestone 8: FastAPI Integration

Exposed the complete RAG application through REST APIs.

### API Endpoints

| Method | Endpoint | Purpose |
|--------|----------|---------|
| GET | /health | Application health |
| POST | /ingest | PDF document ingestion |
| POST | /ask | RAG question answering |

### Implemented Features

- FastAPI application initialization
- Service-layer architecture
- Pydantic request validation
- Pydantic response schemas
- PDF file upload
- Upload size validation
- RAG ingestion integration
- Semantic retrieval integration
- GPT answer generation
- HTTP exception handling
- Application lifespan management
- Swagger API documentation
- API integration testing

### Run Application

python -m uvicorn enterprise_knowledge_assistant.main:app --reload

### API Documentation

http://127.0.0.1:8000/docs