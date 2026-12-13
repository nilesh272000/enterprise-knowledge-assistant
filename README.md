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