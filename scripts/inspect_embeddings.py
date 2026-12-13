
from pathlib import Path

from enterprise_knowledge_assistant.ingestion.pdf_loader import (
    extract_pdf_pages,
)

from enterprise_knowledge_assistant.chunking.chunker import (
    chunk_pages,
)

from enterprise_knowledge_assistant.embeddings.openai_embedder import (
    embed_texts,
    EMBEDDING_MODEL,
    EMBEDDING_DIMENSIONS,
)


# Locate the project root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Input document.
PDF_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "attention_is_all_you_need.pdf"
)


def main() -> None:

    print("=" * 60)
    print("ENTERPRISE KNOWLEDGE ASSISTANT")
    print("EMBEDDING GENERATION")
    print("=" * 60)

    # Step 1: Extract PDF text.
    print("\nStep 1: Extracting PDF text...")

    pages = extract_pdf_pages(PDF_PATH)

    print(f"Total pages: {len(pages)}")

    # Step 2: Generate text chunks.
    print("\nStep 2: Generating chunks...")

    chunks = chunk_pages(
        pages,
        chunk_size=1000,
        chunk_overlap=150,
    )

    print(f"Total chunks: {len(chunks)}")

    if not chunks:
        print("No chunks available for embedding.")
        return

    # Step 3: Extract text from each chunk.
    texts = [
        chunk.page_content
        for chunk in chunks
    ]

    print("\nStep 3: Generating embeddings...")

    print(f"Model: {EMBEDDING_MODEL}")

    print(
        f"Expected dimensions: "
        f"{EMBEDDING_DIMENSIONS}"
    )

    # Step 4: Generate embeddings.
    embeddings = embed_texts(
        texts,
        batch_size=100,
    )

    # Step 5: Verify the results.
    if len(embeddings) != len(chunks):
        raise RuntimeError(
            "Chunk count and embedding count do not match."
        )

    print("\nEmbedding generation completed.")

    print(f"Total chunks: {len(chunks)}")

    print(f"Total embeddings: {len(embeddings)}")

    # Step 6: Inspect embedding dimensions.
    print(
        f"First embedding dimensions: "
        f"{len(embeddings[0])}"
    )

    # Step 7: Inspect first three vectors.
    print("\nFirst three embedding previews:")

    for index, (chunk, vector) in enumerate(
        zip(chunks[:3], embeddings[:3], strict=True)
    ):

        print("\n" + "-" * 60)

        print(f"Chunk index: {index}")

        print(f"Source: {chunk.metadata['source']}")

        print(f"Page: {chunk.metadata['page']}")

        print(f"Vector dimensions: {len(vector)}")

        print(f"First 10 vector values: {vector[:10]}")

        print("Original text preview:")

        print(chunk.page_content[:200])

    print("\n" + "=" * 60)
    print("EMBEDDING PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 60)


if __name__ == "__main__":
    main()
