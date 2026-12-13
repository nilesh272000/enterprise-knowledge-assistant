
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from enterprise_knowledge_assistant.embeddings.openai_embedder import (
    EMBEDDING_DIMENSIONS,
    embed_texts,
)


def make_embedding(value: float) -> list[float]:
    """Create a simulated embedding vector."""

    return [value] * EMBEDDING_DIMENSIONS


def make_response(vectors: list[list[float]]):
    """Create a simulated OpenAI API response."""

    data = [
        SimpleNamespace(
            index=index,
            embedding=vector,
        )
        for index, vector in enumerate(vectors)
    ]

    return SimpleNamespace(data=data)


def test_embedding_dimensions_are_correct():
    """Verify that returned vectors have 1536 dimensions."""

    client = Mock()

    client.embeddings.create.return_value = make_response(
        [make_embedding(0.1)]
    )

    vectors = embed_texts(
        ["Transformer architecture"],
        client=client,
    )

    assert len(vectors) == 1

    assert len(vectors[0]) == 1536


def test_embedding_order_is_preserved():
    """Verify vectors are returned in input order."""

    client = Mock()

    # Deliberately return the results out of order.
    client.embeddings.create.return_value = SimpleNamespace(
        data=[
            SimpleNamespace(
                index=1,
                embedding=make_embedding(2.0),
            ),
            SimpleNamespace(
                index=0,
                embedding=make_embedding(1.0),
            ),
        ]
    )

    vectors = embed_texts(
        ["First text", "Second text"],
        client=client,
    )

    assert vectors[0][0] == 1.0

    assert vectors[1][0] == 2.0


def test_empty_input_returns_empty_list():
    """Verify that no API call is made for empty input."""

    client = Mock()

    vectors = embed_texts(
        [],
        client=client,
    )

    assert vectors == []

    client.embeddings.create.assert_not_called()


def test_batching():
    """Verify that text inputs are processed in batches."""

    client = Mock()

    client.embeddings.create.side_effect = [
        make_response(
            [
                make_embedding(0.1),
                make_embedding(0.2),
            ]
        ),
        make_response(
            [
                make_embedding(0.3),
            ]
        ),
    ]

    vectors = embed_texts(
        ["Text one", "Text two", "Text three"],
        client=client,
        batch_size=2,
    )

    assert len(vectors) == 3

    assert client.embeddings.create.call_count == 2


def test_empty_text_is_rejected():
    """Verify that blank text is not sent to the API."""

    with pytest.raises(ValueError):

        embed_texts(
            ["Valid text", "   "],
            client=Mock(),
        )


@pytest.mark.parametrize(
    "batch_size",
    [0, -1, 2049],
)
def test_invalid_batch_size_is_rejected(batch_size):
    """Verify that invalid batch sizes are rejected."""

    with pytest.raises(ValueError):

        embed_texts(
            ["Sample text"],
            client=Mock(),
            batch_size=batch_size,
        )


def test_unexpected_embedding_dimension_is_rejected():
    """Verify that an incorrectly sized vector is rejected."""

    client = Mock()

    client.embeddings.create.return_value = make_response(
        [[0.1, 0.2, 0.3]]
    )

    with pytest.raises(RuntimeError):

        embed_texts(
            ["Sample text"],
            client=client,
        )
