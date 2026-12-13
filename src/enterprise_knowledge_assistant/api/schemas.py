
from pydantic import BaseModel, Field, field_validator


class HealthResponse(BaseModel):
    status: str
    service: str


class AskRequest(BaseModel):
    """Request schema for asking a RAG question."""

    question: str = Field(
        min_length=1,
        max_length=2000,
        description="Question about the indexed documents.",
    )

    top_k: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Number of document chunks to retrieve.",
    )

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:

        value = value.strip()

        if not value:
            raise ValueError(
                "Question cannot be empty."
            )

        return value


class SourceResponse(BaseModel):
    """Source information returned with an answer."""

    reference: str
    source: str
    page: int
    chunk_index: int
    score: float
    cited: bool


class AskResponse(BaseModel):
    """Response schema for RAG question answering."""

    question: str
    answer: str
    model: str
    retrieved_count: int
    sources: list[SourceResponse]


class IngestResponse(BaseModel):
    """Response schema for PDF ingestion."""

    source: str
    pages_extracted: int
    chunks_created: int
    records_upserted: int
    namespace: str
