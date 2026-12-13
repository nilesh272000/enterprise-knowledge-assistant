
from unittest.mock import Mock

import pytest

from enterprise_knowledge_assistant.retrieval import (
    retriever,
)


class FakeMatch:
    """Simulate a Pinecone search result."""

    def __init__(
        self,
        record_id,
        score,
        fields,
    ):
        self.id = record_id
        self.score = score
        self.fields = fields

    def get(self, key, default=None):
        return self.fields.get(key, default)


def test_retrieve_chunks_returns_ranked_results(monkeypatch):
    """Verify that retrieval returns Pinecone matches."""

    fake_index = Mock()

    captured = {}

    def fake_embed_texts(texts):

        captured["texts"] = texts

        return [[0.1] * 1536]

    def fake_search_similar(
        index,
        query_embedding,
        namespace,
        top_k,
    ):

        captured["index"] = index
        captured["query_embedding"] = query_embedding
        captured["namespace"] = namespace
        captured["top_k"] = top_k

        return [
            FakeMatch(
                record_id="chunk-001",
                score=0.92,
                fields={
                    "text": "Transformer uses attention.",
                    "source": "sample.pdf",
                    "page": 1,
                    "chunk_index": 0,
                    "start_index": 0,
                },
            )
        ]

    monkeypatch.setattr(
        retriever,
        "embed_texts",
        fake_embed_texts,
    )

    monkeypatch.setattr(
        retriever,
        "search_similar",
        fake_search_similar,
    )

    results = retriever.retrieve_chunks(
        question="What is attention?",
        index=fake_index,
        top_k=3,
        namespace="test-namespace",
    )

    assert len(results) == 1

    assert results[0]["id"] == "chunk-001"

    assert results[0]["score"] == 0.92

    assert results[0]["text"] == (
        "Transformer uses attention."
    )

    assert results[0]["page"] == 1

    assert captured["texts"] == [
        "What is attention?"
    ]

    assert captured["index"] is fake_index

    assert captured["top_k"] == 3


def test_empty_question_is_rejected():

    with pytest.raises(ValueError):

        retriever.retrieve_chunks(
            question="   ",
            index=Mock(),
        )


def test_invalid_top_k_is_rejected():

    with pytest.raises(ValueError):

        retriever.retrieve_chunks(
            question="What is attention?",
            index=Mock(),
            top_k=0,
        )


def test_invalid_namespace_is_rejected():

    with pytest.raises(ValueError):

        retriever.retrieve_chunks(
            question="What is attention?",
            index=Mock(),
            namespace=" ",
        )


def test_no_matches_returns_empty_list(monkeypatch):
    """Verify that empty Pinecone results are handled."""

    monkeypatch.setattr(
        retriever,
        "embed_texts",
        lambda texts: [[0.1] * 1536],
    )

    monkeypatch.setattr(
        retriever,
        "search_similar",
        lambda **kwargs: [],
    )

    results = retriever.retrieve_chunks(
        question="What is attention?",
        index=Mock(),
    )

    assert results == []
