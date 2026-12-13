
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated

from fastapi import (
    APIRouter,
    Depends,
    File,
    HTTPException,
    Request,
    UploadFile,
)

from starlette.concurrency import run_in_threadpool

from enterprise_knowledge_assistant.services.rag_service import (
    RAGService,
)

from enterprise_knowledge_assistant.api.schemas import (
    HealthResponse,
    AskRequest,
    AskResponse,
    IngestResponse,
)


logger = logging.getLogger(__name__)

router = APIRouter()

MAX_UPLOAD_SIZE_BYTES = 20 * 1024 * 1024


def get_rag_service(request: Request) -> RAGService:
    """
    Retrieve the shared RAGService from application state.
    """

    service = getattr(
        request.app.state,
        "rag_service",
        None,
    )

    if service is None:
        raise HTTPException(
            status_code=503,
            detail="RAG service is not initialized.",
        )

    return service


@router.get(
    "/health",
    response_model=HealthResponse,
)
def health_check():

    return {
        "status": "ok",
        "service": "enterprise-knowledge-assistant",
    }


@router.post(
    "/ask",
    response_model=AskResponse,
)
def ask_question(
    payload: AskRequest,
    service: Annotated[
        RAGService,
        Depends(get_rag_service)
    ],
):
    """
    Retrieve relevant PDF content and generate an answer.
    """

    try:

        result = service.answer_question(
            question=payload.question,
            top_k=payload.top_k,
        )

        return result

    except ValueError as exc:

        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    except Exception as exc:

        logger.exception("RAG question answering failed.")

        raise HTTPException(
            status_code=502,
            detail="Unable to complete the RAG request. "
                   "Please try again later.",
        ) from exc


@router.post(
    "/ingest",
    response_model=IngestResponse,
    status_code=201,
)
async def ingest_document(
    file: Annotated[
        UploadFile,
        File(description="Upload a PDF document."),
    ],
    service: Annotated[
        RAGService,
        Depends(get_rag_service)
    ],
):
    """
    Upload a PDF and store its chunks in Pinecone.
    """

    try:

        # Step 1: Validate filename.
        raw_filename = file.filename or ""

        safe_filename = Path(
            raw_filename.replace("\\", "/")
        ).name

        if not safe_filename:
            raise HTTPException(
                status_code=400,
                detail="A valid filename is required.",
            )

        if Path(safe_filename).suffix.lower() != ".pdf":
            raise HTTPException(
                status_code=400,
                detail="Only PDF files are supported.",
            )

        # Step 2: Read the upload with a size limit.
        content = await file.read(
            MAX_UPLOAD_SIZE_BYTES + 1
        )

        if len(content) > MAX_UPLOAD_SIZE_BYTES:
            raise HTTPException(
                status_code=413,
                detail="PDF exceeds the 20 MB upload limit.",
            )

        if not content:
            raise HTTPException(
                status_code=400,
                detail="Uploaded PDF is empty.",
            )

        # Step 3: Save to a temporary directory.
        with TemporaryDirectory(
            prefix="enterprise-knowledge-"
        ) as temporary_directory:

            pdf_path = (
                Path(temporary_directory)
                / safe_filename
            )

            pdf_path.write_bytes(content)

            # Step 4: Run blocking RAG ingestion
            # in a worker thread.
            result = await run_in_threadpool(
                service.ingest_pdf,
                pdf_path,
            )

        return result

    except HTTPException:
        raise

    except ValueError as exc:

        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except Exception as exc:

        logger.exception("PDF ingestion failed.")

        raise HTTPException(
            status_code=502,
            detail="Unable to ingest the PDF. "
                   "Please check the document and try again.",
        ) from exc

    finally:
        await file.close()
