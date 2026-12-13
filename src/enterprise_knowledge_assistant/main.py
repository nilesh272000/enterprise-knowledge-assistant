
import logging

from contextlib import asynccontextmanager

from fastapi import FastAPI

from enterprise_knowledge_assistant.api.routes import (
    router,
)

from enterprise_knowledge_assistant.services.rag_service import (
    RAGService,
)

from enterprise_knowledge_assistant.vector_store.pinecone_store import (
    create_pinecone_client,
    ensure_pinecone_index,
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
)

logger = logging.getLogger(__name__)


def create_app(
    rag_service: RAGService | None = None,
) -> FastAPI:
    """
    Create the FastAPI application.

    An optional RAGService can be injected for testing.
    Otherwise, external dependencies are initialized
    during application startup.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI):

        if rag_service is not None:

            # Use injected service during testing.
            app.state.rag_service = rag_service

        else:

            # Connect to Pinecone during startup.
            logger.info("Initializing Pinecone connection...")

            pinecone_client = create_pinecone_client()

            index = ensure_pinecone_index(
                pinecone_client
            )

            app.state.rag_service = RAGService(
                index=index
            )

            logger.info(
                "RAG service initialized successfully."
            )

        yield

        # Application shutdown.
        logger.info("Shutting down application.")

    app = FastAPI(
        title="Enterprise Knowledge Assistant",
        description=(
            "PDF-based Retrieval Augmented Generation API "
            "using OpenAI and Pinecone."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    app.include_router(router)

    return app


# Main application instance.
app = create_app()
