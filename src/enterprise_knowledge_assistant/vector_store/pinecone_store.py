
import os
from pathlib import Path
from collections.abc import Sequence

from dotenv import load_dotenv
from pinecone import DenseVectorQuery, Pinecone
from langchain_core.documents import Document

from enterprise_knowledge_assistant.embeddings.openai_embedder import (
    EMBEDDING_DIMENSIONS,
)


# Load local environment variables.
load_dotenv()


# Pinecone configuration.
INDEX_NAME = os.getenv(
    "PINECONE_INDEX_NAME",
    "enterprise-knowledge-assistant",
)

NAMESPACE = os.getenv(
    "PINECONE_NAMESPACE",
    "attention-is-all-you-need",
)

VECTOR_FIELD = "embedding"


def create_pinecone_client(
    api_key: str | None = None,
) -> Pinecone:
    """
    Create an authenticated Pinecone client.
    """

    api_key = api_key or os.getenv("PINECONE_API_KEY")

    if not api_key:
        raise RuntimeError(
            "PINECONE_API_KEY is missing. "
            "Configure it in your local .env file."
        )

    return Pinecone(api_key=api_key)


def ensure_pinecone_index(
    client: Pinecone,
    index_name: str = INDEX_NAME,
    dimension: int = EMBEDDING_DIMENSIONS,
) :
    """
    Create the Pinecone index if it does not exist.

    If it already exists, verify its vector configuration.
    """

    if dimension <= 0:
        raise ValueError(
            "Embedding dimension must be positive."
        )

    # Get existing index names.
    existing_indexes = {
        item.name for item in client.indexes.list()
    }

    if index_name not in existing_indexes:

        print(f"Creating Pinecone index: {index_name}")

        client.indexes.create(
            name=index_name,

            schema={
                "fields": {
                    VECTOR_FIELD: {
                        "type": "dense_vector",
                        "dimension": dimension,
                        "metric": "cosine",
                    }
                }
            },

            deployment={
                "deployment_type": "managed",
                "cloud": os.getenv(
                    "PINECONE_CLOUD",
                    "aws",
                ),
                "region": os.getenv(
                    "PINECONE_REGION",
                    "us-east-1",
                ),
            },

            timeout=120,
        )

        print("Pinecone index created successfully.")

    else:

        print(
            f"Pinecone index already exists: {index_name}"
        )

        description = client.indexes.describe(index_name)

        vector_field = description.schema.fields.get(
            VECTOR_FIELD
        )

        if vector_field is None:
            raise ValueError(
                f"Index is missing the '{VECTOR_FIELD}' field."
            )

        if vector_field.dimension != dimension:
            raise ValueError(
                f"Index dimension mismatch. "
                f"Expected {dimension}, "
                f"found {vector_field.dimension}."
            )

    # Return an index-specific client.
    return client.index(index_name)


def build_pinecone_documents(
    chunks: Sequence[Document],
    embeddings: Sequence[Sequence[float]],
) -> list[dict]:
    """
    Combine chunks, embeddings and metadata
    into Pinecone document records.
    """

    # Verify input counts.
    if len(chunks) != len(embeddings):
        raise ValueError(
            "Chunk count and embedding count must match."
        )

    records = []

    for chunk, embedding in zip(
        chunks,
        embeddings,
        strict=True,
    ):

        if not chunk.page_content.strip():
            raise ValueError(
                "Cannot store an empty chunk."
            )

        if len(embedding) != EMBEDDING_DIMENSIONS:
            raise ValueError(
                f"Expected {EMBEDDING_DIMENSIONS} dimensions, "
                f"received {len(embedding)}."
            )

        metadata = chunk.metadata

        source = str(metadata.get("source", "unknown.pdf"))

        page = int(metadata.get("page", 0))

        chunk_index = int(
            metadata.get("chunk_index", len(records))
        )

        start_index = int(
            metadata.get("start_index", 0)
        )

        # Generate deterministic unique IDs.
        document_name = Path(source).stem

        vector_id = (
            f"{document_name}"
            f"-p{page:04d}"
            f"-c{chunk_index:05d}"
        )

        record = {
            "_id": vector_id,

            VECTOR_FIELD: [
                float(value) for value in embedding
            ],

            # Original extracted text.
            "text": chunk.page_content,

            # Original document metadata.
            "source": source,
            "page": page,
            "chunk_index": chunk_index,
            "start_index": start_index,
        }

        records.append(record)

    return records


def upsert_chunks(
    index,
    chunks: Sequence[Document],
    embeddings: Sequence[Sequence[float]],
    namespace: str = NAMESPACE,
    batch_size: int = 50,
) -> dict:
    """
    Store document chunks and embeddings in Pinecone.

    Records are written in smaller batches.
    """

    if batch_size <= 0:
        raise ValueError(
            "batch_size must be greater than zero."
        )

    if not namespace:
        raise ValueError("Namespace cannot be empty.")

    records = build_pinecone_documents(
        chunks,
        embeddings,
    )

    total_upserted = 0

    # Process records in smaller batches.
    for start in range(0, len(records), batch_size):

        batch = records[start:start + batch_size]

        response = index.documents.upsert(
            namespace=namespace,
            documents=batch,
        )

        total_upserted += response.upserted_count

    return {
        "upserted_count": total_upserted,
        "ids": [record["_id"] for record in records],
    }


def search_similar(
    index,
    query_embedding: Sequence[float],
    namespace: str = NAMESPACE,
    top_k: int = 3,
):
    """
    Retrieve the most similar documents from Pinecone
    using a pre-generated query embedding.
    """

    if len(query_embedding) != EMBEDDING_DIMENSIONS:
        raise ValueError(
            f"Query vector must contain "
            f"{EMBEDDING_DIMENSIONS} dimensions."
        )

    if top_k <= 0:
        raise ValueError(
            "top_k must be greater than zero."
        )

    response = index.documents.search(
        namespace=namespace,

        top_k=top_k,

        score_by=[
            DenseVectorQuery(
                field=VECTOR_FIELD,
                values=list(query_embedding),
            )
        ],

        include_fields=[
            "text",
            "source",
            "page",
            "chunk_index",
            "start_index",
        ],
    )

    return response.matches
