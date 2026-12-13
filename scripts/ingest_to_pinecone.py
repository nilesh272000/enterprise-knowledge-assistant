
from pathlib import Path
import time

from enterprise_knowledge_assistant.ingestion.pdf_loader import (
    extract_pdf_pages,
)

from enterprise_knowledge_assistant.chunking.chunker import (
    chunk_pages,
)

from enterprise_knowledge_assistant.embeddings.openai_embedder import (
    embed_texts,
)

from enterprise_knowledge_assistant.vector_store.pinecone_store import (
    create_pinecone_client,
    ensure_pinecone_index,
    upsert_chunks,
    search_similar,
    INDEX_NAME,
    NAMESPACE,
)


# Locate project root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Input PDF.
PDF_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "attention_is_all_you_need.pdf"
)


def wait_for_first_record(
    index,
    vector_id: str,
    timeout_seconds: int = 60,
) -> None:
    """
    Wait until Pinecone makes the first upserted
    document available for fetching.

    Pinecone upserts are eventually consistent.
    """

    deadline = time.monotonic() + timeout_seconds

    while time.monotonic() < deadline:

        response = index.documents.fetch(
            namespace=NAMESPACE,
            ids=[vector_id],
            include_fields=["text"],
        )

        if vector_id in response.documents:
            print("Pinecone record is visible.")
            return

        time.sleep(1)

    raise TimeoutError(
        "The first Pinecone record did not become "
        "visible within the configured timeout."
    )


def main() -> None:

    print("=" * 60)
    print("ENTERPRISE KNOWLEDGE ASSISTANT")
    print("PINECONE INGESTION PIPELINE")
    print("=" * 60)

    # Step 1: Connect to Pinecone.
    print("\nStep 1: Connecting to Pinecone...")

    client = create_pinecone_client()

    # Step 2: Create or reuse the index.
    print("\nStep 2: Checking Pinecone index...")

    index = ensure_pinecone_index(client)

    print(f"Index: {INDEX_NAME}")
    print(f"Namespace: {NAMESPACE}")

    # Step 3: Extract PDF pages.
    print("\nStep 3: Extracting PDF text...")

    pages = extract_pdf_pages(PDF_PATH)

    print(f"Extracted pages: {len(pages)}")

    # Step 4: Generate chunks.
    print("\nStep 4: Generating chunks...")

    chunks = chunk_pages(
        pages,
        chunk_size=1000,
        chunk_overlap=150,
    )

    print(f"Generated chunks: {len(chunks)}")

    if not chunks:
        print("No chunks available.")
        return

    # Step 5: Generate OpenAI embeddings.
    print("\nStep 5: Generating embeddings...")

    texts = [
        chunk.page_content
        for chunk in chunks
    ]

    embeddings = embed_texts(
        texts,
        batch_size=100,
    )

    print(f"Generated embeddings: {len(embeddings)}")

    # Step 6: Store vectors in Pinecone.
    print("\nStep 6: Upserting documents...")

    result = upsert_chunks(
        index=index,
        chunks=chunks,
        embeddings=embeddings,
        namespace=NAMESPACE,
        batch_size=50,
    )

    print(
        f"Successfully upserted: "
        f"{result['upserted_count']}"
    )

    if result["upserted_count"] != len(chunks):
        raise RuntimeError(
            "Not all chunks were successfully upserted."
        )

    # Step 7: Wait for the first record to become visible.
    print("\nStep 7: Verifying stored records...")

    wait_for_first_record(
        index,
        result["ids"][0],
    )

    # Step 8: Test similarity search using the first
    # chunk's already-generated embedding.
    print("\nStep 8: Testing similarity search...")

    matches = search_similar(
        index=index,
        query_embedding=embeddings[0],
        namespace=NAMESPACE,
        top_k=3,
    )

    print(f"Retrieved matches: {len(matches)}")

    for match in matches:

        print("\n" + "-" * 60)

        print(f"ID: {match.id}")

        print(f"Similarity score: {match.score}")

        print(f"Source: {match['source']}")

        print(f"Page: {match['page']}")

        print(f"Chunk index: {match['chunk_index']}")

        print("Text preview:")

        print(match["text"][:250])

    print("\n" + "=" * 60)
    print("PINECONE INGESTION COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
