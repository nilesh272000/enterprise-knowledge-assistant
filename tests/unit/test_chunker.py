
import pytest

from enterprise_knowledge_assistant.chunking.chunker import (
    chunk_pages,
)


def create_page(
    text: str,
    page_number: int = 1,
) -> dict:
    """Create a sample extracted PDF page."""

    return {
        "text": text,
        "metadata": {
            "source": "sample.pdf",
            "page": page_number,
            "is_empty": not bool(text.strip()),
        },
    }


def test_chunking_creates_multiple_chunks():
    """Verify that long content is split into chunks."""

    text = " ".join(
        ["Transformer attention mechanism"] * 30
    )

    pages = [create_page(text)]

    chunks = chunk_pages(
        pages,
        chunk_size=120,
        chunk_overlap=20,
    )

    assert len(chunks) > 1

    assert all(
        len(chunk.page_content) <= 120
        for chunk in chunks
    )


def test_chunk_metadata_is_preserved():
    """Verify that original page metadata survives chunking."""

    text = "Attention mechanisms are important. " * 20

    pages = [create_page(text, page_number=3)]

    chunks = chunk_pages(
        pages,
        chunk_size=120,
        chunk_overlap=20,
    )

    assert len(chunks) > 0

    for index, chunk in enumerate(chunks):

        assert chunk.metadata["source"] == "sample.pdf"

        assert chunk.metadata["page"] == 3

        assert chunk.metadata["is_empty"] is False

        assert chunk.metadata["chunk_index"] == index

        assert "start_index" in chunk.metadata


def test_chunk_overlap_is_preserved():
    """Verify overlap between adjacent chunks."""

    text = "x" * 120

    pages = [create_page(text)]

    chunks = chunk_pages(
        pages,
        chunk_size=50,
        chunk_overlap=10,
    )

    assert len(chunks) > 1

    assert (
        chunks[0].page_content[-10:]
        == chunks[1].page_content[:10]
    )


def test_empty_pages_are_skipped():
    """Verify that empty pages do not create chunks."""

    pages = [
        create_page("", page_number=1),
        create_page("   ", page_number=2),
    ]

    chunks = chunk_pages(pages)

    assert chunks == []


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap"),
    [
        (0, 0),
        (-1, 0),
        (100, -1),
        (100, 100),
        (100, 150),
    ],
)
def test_invalid_chunking_configuration(
    chunk_size,
    chunk_overlap,
):
    """Verify that invalid configurations are rejected."""

    pages = [
        create_page("Sample document content.")
    ]

    with pytest.raises(ValueError):

        chunk_pages(
            pages,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
