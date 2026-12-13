
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from enterprise_knowledge_assistant.generation.answer_generator import (
    build_context,
    generate_answer,
    NO_ANSWER_MESSAGE,
)


def create_chunk(
    text="Multi-head attention uses multiple heads.",
    page=3,
):

    return {
        "id": "chunk-001",
        "score": 0.91,
        "text": text,
        "source": "attention_is_all_you_need.pdf",
        "page": page,
        "chunk_index": 5,
        "start_index": 100,
    }


def test_build_context():

    chunks = [
        create_chunk(page=3),
        create_chunk(
            text="The Transformer uses attention.",
            page=4,
        ),
    ]

    context, sources = build_context(chunks)

    assert "[S1]" in context

    assert "[S2]" in context

    assert "Multi-head attention" in context

    assert sources[0]["source"] == (
        "attention_is_all_you_need.pdf"
    )

    assert sources[0]["page"] == 3

    assert sources[1]["page"] == 4


def test_generate_answer_success():

    client = Mock()

    client.responses.create.return_value = (
        SimpleNamespace(
            output_text=(
                "Multi-head attention uses "
                "multiple attention heads [S1]."
            )
        )
    )

    chunks = [create_chunk()]

    result = generate_answer(
        question="What is multi-head attention?",
        retrieved_chunks=chunks,
        client=client,
        model="test-model",
    )

    assert "multiple attention heads" in result["answer"]

    assert result["question"] == (
        "What is multi-head attention?"
    )

    assert result["model"] == "test-model"

    assert result["sources"][0]["cited"] is True

    # Verify that the correct API method was called.
    client.responses.create.assert_called_once()

    call_arguments = (
        client.responses.create.call_args.kwargs
    )

    assert call_arguments["model"] == "test-model"

    assert call_arguments["max_output_tokens"] == 600

    assert "[S1]" in call_arguments["input"]


def test_empty_retrieval_returns_abstention():

    client = Mock()

    result = generate_answer(
        question="What is multi-head attention?",
        retrieved_chunks=[],
        client=client,
    )

    assert result["answer"] == NO_ANSWER_MESSAGE

    assert result["sources"] == []

    # No unnecessary GPT request.
    client.responses.create.assert_not_called()


def test_empty_question_is_rejected():

    with pytest.raises(ValueError):

        generate_answer(
            question="   ",
            retrieved_chunks=[create_chunk()],
            client=Mock(),
        )


def test_unknown_citations_are_removed():

    client = Mock()

    client.responses.create.return_value = (
        SimpleNamespace(
            output_text="Attention uses multiple heads [S1] [S9]."
        )
    )

    result = generate_answer(
        question="Explain attention.",
        retrieved_chunks=[create_chunk()],
        client=client,
    )

    assert "[S1]" in result["answer"]

    assert "[S9]" not in result["answer"]

    assert result["sources"][0]["cited"] is True


def test_empty_model_response_is_rejected():

    client = Mock()

    client.responses.create.return_value = (
        SimpleNamespace(
            output_text="   "
        )
    )

    with pytest.raises(RuntimeError):

        generate_answer(
            question="Explain attention.",
            retrieved_chunks=[create_chunk()],
            client=client,
        )


def test_empty_retrieved_text_is_ignored():

    chunks = [
        create_chunk(text="   ")
    ]

    context, sources = build_context(chunks)

    assert context == ""

    assert sources == []
