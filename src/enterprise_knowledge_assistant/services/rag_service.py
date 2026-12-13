
from pathlib import Path

import pymupdf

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
    upsert_chunks,
    NAMESPACE,
)

from enterprise_knowledge_assistant.retrieval.retriever import (
    retrieve_chunks,
)

from enterprise_knowledge_assistant.generation.answer_generator import (
    generate_answer,
)


class RAGService:
    """
    Application-level service coordinating RAG operations.

    This class connects our existing modules and exposes
    two main operations:

    1. Document ingestion.
    2. Question answering.
    """

    def __init__(self, index):
        self.index = index

    def ingest_pdf(
        self,
        pdf_path: str | Path,
    ) -> dict:
        """
        Extract, chunk, embed and store a PDF document.
        """

        pdf_path = Path(pdf_path)

        # Step 1: Extract PDF content.
        try:
            pages = extract_pdf_pages(pdf_path)

        except Exception as exc:
            raise ValueError(
                "The uploaded document is not a readable PDF."
            ) from exc

        # Step 2: Generate chunks.
        chunks = chunk_pages(
            pages,
            chunk_size=1000,
            chunk_overlap=150,
        )

        if not chunks:
            raise ValueError(
                "The PDF does not contain extractable text."
            )

        # Step 3: Generate embeddings.
        texts = [
            chunk.page_content
            for chunk in chunks
        ]

        embeddings = embed_texts(
            texts,
            batch_size=100,
        )

        # Step 4: Store vectors in Pinecone.
        result = upsert_chunks(
            index=self.index,
            chunks=chunks,
            embeddings=embeddings,
            namespace=NAMESPACE,
            batch_size=50,
        )

        # Step 5: Verify insertion count.
        if result["upserted_count"] != len(chunks):
            raise RuntimeError(
                "Not all document chunks were stored successfully."
            )

        # Step 6: Return ingestion summary.
        return {
            "source": pdf_path.name,
            "pages_extracted": len(pages),
            "chunks_created": len(chunks),
            "records_upserted": result["upserted_count"],
            "namespace": NAMESPACE,
        }

    def answer_question(
        self,
        question: str,
        top_k: int = 3,
    ) -> dict:
        """
        Retrieve document chunks and generate an answer.
        """

        # Step 1: Retrieve relevant document chunks.
        retrieved_chunks = retrieve_chunks(
            question=question,
            index=self.index,
            top_k=top_k,
            namespace=NAMESPACE,
        )

        # Step 2: Generate a grounded answer.
        result = generate_answer(
            question=question,
            retrieved_chunks=retrieved_chunks,
        )

        # Step 3: Add retrieval information.
        return {
            **result,
            "retrieved_count": len(retrieved_chunks),
        }
