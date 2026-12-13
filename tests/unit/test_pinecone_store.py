
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from langchain_core.documents import Document

from enterprise_knowledge_assistant.vector_store.pinecone_store import (
    ensure_pinecone_index,
    build_pinecone_documents,
    upsert_chunks,
    search_similar,
)

from enterprise_knowledge_assistant.embeddings.openai_embedder import (
    EMBEDDING_DIMENSIONS,
)


def create_chunk(
    text="Transformer uses attention mechanisms.",
    page=1,
    chunk_index=0,
):

    return Document(
        page_content=text,
        metadata={
            "source": "sample.pdf",
            "page": page,
            "chunk_index": chunk_index,
            "start_index": 0,
        },
    )


def create_embedding(value=0.1):

    return [value] * EMBEDDING_DIMENSIONS


def test_build_pinecone_documents():

    chunks = [create_chunk()]

    embeddings = [create_embedding()]

    records = build_pinecone_documents(
        chunks,
        embeddings,
    )

    assert len(records) == 1

    assert records[0]["_id"] == (
        "sample-p0001-c00000"
    )

    assert records[0]["text"] == (
        "Transformer uses attention mechanisms."
    )

    assert records[0]["page"] == 1

    assert len(records[0]["embedding"]) == 1536


def test_document_metadata_is_preserved():

    chunks = [create_chunk(page=3, chunk_index=5)]

    records = build_pinecone_documents(
        chunks,
        [create_embedding()],
    )

    assert records[0]["source"] == "sample.pdf"

    assert records[0]["page"] == 3

    assert records[0]["chunk_index"] == 5


def test_mismatched_chunk_and_embedding_counts():

    chunks = [
        create_chunk(),
        create_chunk(page=2, chunk_index=1),
    ]

    embeddings = [create_embedding()]

    with pytest.raises(ValueError):

        build_pinecone_documents(
            chunks,
            embeddings,
        )


def test_invalid_embedding_dimension():

    chunks = [create_chunk()]

    embeddings = [[0.1, 0.2, 0.3]]

    with pytest.raises(ValueError):

        build_pinecone_documents(
            chunks,
            embeddings,
        )


def test_upsert_uses_batches():

    index = Mock()

    index.documents.upsert.side_effect = (
        lambda namespace, documents:
        SimpleNamespace(upserted_count=len(documents))
    )

    chunks = [
        create_chunk(chunk_index=0),
        create_chunk(page=2, chunk_index=1),
        create_chunk(page=3, chunk_index=2),
    ]

    embeddings = [
        create_embedding(0.1),
        create_embedding(0.2),
        create_embedding(0.3),
    ]

    result = upsert_chunks(
        index=index,
        chunks=chunks,
        embeddings=embeddings,
        namespace="test-namespace",
        batch_size=2,
    )

    assert result["upserted_count"] == 3

    assert len(result["ids"]) == 3

    assert index.documents.upsert.call_count == 2


def test_similarity_search():

    index = Mock()

    expected_response = SimpleNamespace(
        matches=[]
    )

    index.documents.search.return_value = (
        expected_response
    )

    results = search_similar(
        index=index,
        query_embedding=create_embedding(),
        namespace="test-namespace",
        top_k=3,
    )

    assert results == []

    index.documents.search.assert_called_once()

    call_arguments = (
        index.documents.search.call_args.kwargs
    )

    assert call_arguments["namespace"] == "test-namespace"

    assert call_arguments["top_k"] == 3

    assert "text" in call_arguments["include_fields"]


def test_invalid_query_dimension():

    index = Mock()

    with pytest.raises(ValueError):

        search_similar(
            index=index,
            query_embedding=[0.1, 0.2],
        )
