
import os
from collections.abc import Sequence

from dotenv import load_dotenv
from openai import OpenAI


# Load variables from the local .env file.
load_dotenv()


# Model configuration.
EMBEDDING_MODEL = os.getenv(
    "OPENAI_EMBEDDING_MODEL",
    "text-embedding-3-small",
)

EMBEDDING_DIMENSIONS = 1536

# Number of texts sent in each API request.
DEFAULT_BATCH_SIZE = 100


def create_openai_client() -> OpenAI:
    """
    Create an authenticated OpenAI client.

    The API key is read from the environment.
    """

    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is missing. "
            "Configure it in your local .env file."
        )

    return OpenAI(api_key=api_key)


def embed_texts(
    texts: Sequence[str],
    *,
    client: OpenAI | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> list[list[float]]:
    """
    Generate embeddings for multiple text inputs.

    Args:
        texts:
            A sequence of non-empty text strings.

        client:
            Optional OpenAI client. Supports dependency
            injection for unit testing.

        batch_size:
            Number of texts sent per API request.

    Returns:
        A list of embedding vectors in the same order
        as the original input texts.

    Raises:
        ValueError:
            If the inputs or batch configuration are invalid.

        RuntimeError:
            If the API returns an unexpected response.
    """

    # 1. Validate batch size.
    if not 1 <= batch_size <= 2048:
        raise ValueError(
            "batch_size must be between 1 and 2048."
        )

    # 2. Handle empty input.
    if not texts:
        return []

    # 3. Validate individual texts.
    for index, text in enumerate(texts):

        if not isinstance(text, str):
            raise ValueError(
                f"Input at index {index} must be a string."
            )

        if not text.strip():
            raise ValueError(
                f"Input text at index {index} is empty."
            )

    # 4. Create the client only when required.
    if client is None:
        client = create_openai_client()

    all_embeddings: list[list[float]] = []

    # 5. Process texts in batches.
    for start in range(0, len(texts), batch_size):

        batch = texts[start:start + batch_size]

        # 6. Call the OpenAI embeddings API.
        response = client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=list(batch),
            dimensions=EMBEDDING_DIMENSIONS,
        )

        # 7. Sort the results by their original batch index.
        ordered_results = sorted(
            response.data,
            key=lambda item: item.index,
        )

        # 8. Verify the API returned one vector per input.
        if len(ordered_results) != len(batch):
            raise RuntimeError(
                "The number of returned embeddings "
                "does not match the input batch size."
            )

        # 9. Extract the numerical vectors.
        batch_embeddings = [
            item.embedding
            for item in ordered_results
        ]

        # 10. Verify embedding dimensions.
        for vector in batch_embeddings:

            if len(vector) != EMBEDDING_DIMENSIONS:
                raise RuntimeError(
                    "Unexpected embedding dimension. "
                    f"Expected {EMBEDDING_DIMENSIONS}, "
                    f"received {len(vector)}."
                )

        # 11. Preserve the input ordering.
        all_embeddings.extend(batch_embeddings)

    # 12. Return all generated vectors.
    return all_embeddings
