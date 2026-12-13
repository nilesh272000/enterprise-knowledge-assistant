
from enterprise_knowledge_assistant.vector_store.pinecone_store import (
    create_pinecone_client,
    ensure_pinecone_index,
    INDEX_NAME,
    NAMESPACE,
)

from enterprise_knowledge_assistant.retrieval.retriever import (
    retrieve_chunks,
)

from enterprise_knowledge_assistant.generation.answer_generator import (
    generate_answer,
)


def main() -> None:

    print("=" * 65)
    print("ENTERPRISE KNOWLEDGE ASSISTANT")
    print("PDF QUESTION ANSWERING")
    print("=" * 65)

    # Step 1: Get the user's question.
    question = input(
        "\nAsk a question about the research paper: "
    ).strip()

    if not question:
        print("Please enter a valid question.")
        return

    # Step 2: Connect to Pinecone.
    print("\nConnecting to Pinecone...")

    client = create_pinecone_client()

    index = ensure_pinecone_index(client)

    print(f"Index: {INDEX_NAME}")

    print(f"Namespace: {NAMESPACE}")

    # Step 3: Retrieve relevant chunks.
    print("\nRetrieving relevant document chunks...")

    retrieved_chunks = retrieve_chunks(
        question=question,
        index=index,
        top_k=3,
        namespace=NAMESPACE,
    )

    print(
        f"Retrieved chunks: {len(retrieved_chunks)}"
    )

    # Step 4: Generate the answer.
    print("\nGenerating answer using GPT...")

    result = generate_answer(
        question=question,
        retrieved_chunks=retrieved_chunks,
    )

    # Step 5: Display the answer.
    print("\n" + "=" * 65)

    print("ANSWER")

    print("=" * 65)

    print(result["answer"])

    # Step 6: Display source references.
    print("\n" + "=" * 65)

    print("SOURCE REFERENCES")

    print("=" * 65)

    if not result["sources"]:

        print("No source documents available.")

    else:

        for source in result["sources"]:

            citation_status = (
                "Cited in answer"
                if source["cited"]
                else "Retrieved context"
            )

            print(
                f"\n{source['reference']} "
                f"({citation_status})"
            )

            print(f"Source: {source['source']}")

            print(f"Page: {source['page']}")

            print(
                f"Chunk index: "
                f"{source['chunk_index']}"
            )

            print(
                f"Retrieval score: "
                f"{source['score']:.4f}"
            )

    print("\n" + "=" * 65)

    print("RAG EXECUTION COMPLETED")

    print("=" * 65)


if __name__ == "__main__":
    main()
