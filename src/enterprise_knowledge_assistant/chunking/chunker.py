
from collections.abc import Sequence

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from enterprise_knowledge_assistant.ingestion.pdf_loader import (
    ExtractedPage,
)


def chunk_pages(
    pages: Sequence[ExtractedPage],
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[Document]:
    """
    Split extracted PDF pages into smaller text chunks.

    Each chunk retains its original source and page metadata.

    Args:
        pages: Page-level records returned by the PDF loader.
        chunk_size: Maximum target chunk size in characters.
        chunk_overlap: Target overlap between consecutive chunks.

    Returns:
        A list of LangChain Document objects.

    Raises:
        ValueError: If chunking configuration is invalid.
    """

    # 1. Validate chunk size.
    if chunk_size <= 0:
        raise ValueError(
            "chunk_size must be greater than zero."
        )

    # 2. Validate chunk overlap.
    if chunk_overlap < 0:
        raise ValueError(
            "chunk_overlap cannot be negative."
        )

    if chunk_overlap >= chunk_size:
        raise ValueError(
            "chunk_overlap must be smaller than chunk_size."
        )

    # 3. Convert extracted pages into LangChain Documents.
    documents: list[Document] = []

    for page in pages:

        # Skip empty or whitespace-only pages.
        page_text = page["text"].strip()

        if not page_text:
            continue

        document = Document(
            page_content=page_text,
            metadata=dict(page["metadata"]),
        )

        documents.append(document)

    # 4. Configure the recursive text splitter.
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=[
            "\n\n",
            "\n",
            " ",
            "",
        ],
        add_start_index=True,
    )

    # 5. Split the documents while preserving metadata.
    chunks = text_splitter.split_documents(documents)

    # 6. Add a sequential chunk index.
    for chunk_index, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = chunk_index

    # 7. Return all generated chunks.
    return chunks
