
from typing import TypedDict

from enterprise_knowledge_assistant.embeddings.openai_embedder import (
    embed_texts,
)

from enterprise_knowledge_assistant.vector_store.pinecone_store import (
    NAMESPACE,
    search_similar,
)


class RetrievedChunk(TypedDict):
    """Represents a chunk retrieved from Pinecone."""

    id: str
    score: float
    text: str
    source: str
    page: int
    chunk_index: int
    start_index: int


def retrieve_chunks(
    question: str,
    index,
    top_k: int = 3,
    namespace: str = NAMESPACE,
) -> list[RetrievedChunk]:
    """
    Retrieve semantically relevant document chunks.

    Steps:
        1. Validate the user question.
        2. Generate its embedding.
        3. Search Pinecone using the query vector.
        4. Extract matching text and metadata.
        5. Return ranked results.

    Args:
        question:
            User's natural-language question.

        index:
            Connected Pinecone index client.

        top_k:
            Number of relevant chunks to retrieve.

        namespace:
            Pinecone namespace to search.

    Returns:
        Ranked document chunks with their metadata.

    Raises:
        ValueError:
            If the question or retrieval parameters are invalid.

        RuntimeError:
            If embedding generation returns an unexpected result.
    """

    # 1. Validate the user question.
    if not isinstance(question, str):
        raise ValueError(
            "Question must be a string."
        )

    question = question.strip()

    if not question:
        raise ValueError(
            "Question cannot be empty."
        )

    # 2. Validate top_k.
    if (
        not isinstance(top_k, int)
        or isinstance(top_k, bool)
        or top_k <= 0
    ):
        raise ValueError(
            "top_k must be a positive integer."
        )

    # 3. Validate namespace.
    if not isinstance(namespace, str) or not namespace.strip():
        raise ValueError(
            "Namespace cannot be empty."
        )

    # 4. Generate embedding for the user question.
    query_embeddings = embed_texts([question])

    # 5. Verify embedding response.
    if len(query_embeddings) != 1:
        raise RuntimeError(
            "Expected exactly one query embedding."
        )

    query_embedding = query_embeddings[0]

    # 6. Search Pinecone.
    matches = search_similar(
        index=index,
        query_embedding=query_embedding,
        namespace=namespace,
        top_k=top_k,
    )

    # 7. Convert Pinecone matches into application results.
    retrieved_chunks: list[RetrievedChunk] = []

    for match in matches:

        result: RetrievedChunk = {
            "id": match.id,
            "score": float(match.score),
            "text": match.get("text", ""),
            "source": match.get("source", "unknown"),
            "page": int(match.get("page", 0)),
            "chunk_index": int(
                match.get("chunk_index", 0)
            ),
            "start_index": int(
                match.get("start_index", 0)
            ),
        }

        retrieved_chunks.append(result)

    # 8. Return results in Pinecone's ranked order.
    return retrieved_chunks
