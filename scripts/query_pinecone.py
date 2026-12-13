
from enterprise_knowledge_assistant.vector_store.pinecone_store import (
    create_pinecone_client,
    ensure_pinecone_index,
    INDEX_NAME,
    NAMESPACE,
)

from enterprise_knowledge_assistant.retrieval.retriever import (
    retrieve_chunks,
)


def main() -> None:

    print("=" * 65)
    print("ENTERPRISE KNOWLEDGE ASSISTANT")
    print("SEMANTIC RETRIEVAL")
    print("=" * 65)

    # Step 1: Connect to Pinecone.
    print("\nConnecting to Pinecone...")

    client = create_pinecone_client()

    index = ensure_pinecone_index(client)

    print(f"Index: {INDEX_NAME}")
    print(f"Namespace: {NAMESPACE}")

    # Step 2: Ask the user for a question.
    question = input(
        "\nEnter your question about the research paper: "
    ).strip()

    if not question:
        print("Question cannot be empty.")
        return

    # Step 3: Retrieve relevant chunks.
    print("\nGenerating query embedding...")

    print("Searching Pinecone...")

    results = retrieve_chunks(
        question=question,
        index=index,
        top_k=3,
        namespace=NAMESPACE,
    )

    # Step 4: Handle empty results.
    if not results:
        print("\nNo matching documents were found.")
        print(
            "Check that ingestion completed and that "
            "the index and namespace are correct."
        )
        return

    # Step 5: Display retrieved documents.
    print("\n" + "=" * 65)

    print("RETRIEVAL RESULTS")

    print("=" * 65)

    print(f"\nUser question: {question}")

    print(f"Retrieved chunks: {len(results)}")

    for rank, result in enumerate(results, start=1):

        print("\n" + "-" * 65)

        print(f"RANK: {rank}")

        print(f"ID: {result['id']}")

        print(f"SIMILARITY SCORE: {result['score']:.4f}")

        print(f"SOURCE: {result['source']}")

        print(f"PAGE: {result['page']}")

        print(f"CHUNK INDEX: {result['chunk_index']}")

        print("\nRETRIEVED TEXT:")

        print(result["text"][:1000])

    print("\n" + "=" * 65)

    print("SEMANTIC RETRIEVAL COMPLETED")

    print("=" * 65)


if __name__ == "__main__":
    main()
