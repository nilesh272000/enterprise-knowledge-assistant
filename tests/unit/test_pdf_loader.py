
from pathlib import Path

import pymupdf
import pytest

from enterprise_knowledge_assistant.ingestion.pdf_loader import (
    extract_pdf_pages
)


def create_sample_pdf(
    pdf_path: Path,
    text: str = ""
) -> None:
    """Create a small temporary PDF for testing."""

    with pymupdf.open() as document:

        page = document.new_page()

        if text:
            page.insert_text(
                (72, 72),
                text
            )

        document.save(pdf_path)


def test_extract_pdf_text_and_metadata(tmp_path):
    """Verify that PDF text and metadata are extracted."""

    pdf_path = tmp_path / "sample.pdf"

    create_sample_pdf(
        pdf_path,
        "Hello, this is a RAG test document."
    )

    result = extract_pdf_pages(pdf_path)

    assert len(result) == 1

    assert (
        "Hello, this is a RAG test document."
        in result[0]["text"]
    )

    assert result[0]["metadata"]["source"] == "sample.pdf"

    assert result[0]["metadata"]["page"] == 1

    assert result[0]["metadata"]["is_empty"] is False


def test_empty_page_is_preserved(tmp_path):
    """Verify that an empty page is not silently discarded."""

    pdf_path = tmp_path / "empty.pdf"

    create_sample_pdf(pdf_path)

    result = extract_pdf_pages(pdf_path)

    assert len(result) == 1
    assert result[0]["text"] == ""
    assert result[0]["metadata"]["is_empty"] is True


def test_missing_pdf_raises_error(tmp_path):
    """Verify that missing PDF files are handled."""

    pdf_path = tmp_path / "missing.pdf"

    with pytest.raises(FileNotFoundError):
        extract_pdf_pages(pdf_path)


def test_non_pdf_extension_raises_error(tmp_path):
    """Verify that non-PDF files are rejected."""

    text_file = tmp_path / "document.txt"

    text_file.write_text(
        "This is not a PDF.",
        encoding="utf-8"
    )

    with pytest.raises(ValueError):
        extract_pdf_pages(text_file)
