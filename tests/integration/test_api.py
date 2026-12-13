
from pathlib import Path

import pytest

from fastapi.testclient import TestClient

from enterprise_knowledge_assistant.main import (
    create_app,
)

from enterprise_knowledge_assistant.api import routes


class FakeRAGService:
    """
    Simulated RAG service for API testing.

    No real OpenAI or Pinecone requests are made.
    """

    def __init__(self):
        self.received_question = None
        self.received_top_k = None
        self.received_filename = None

        self.fail_on_ask = False

    def answer_question(
        self,
        question: str,
        top_k: int = 3,
    ):

        if self.fail_on_ask:
            raise RuntimeError("Simulated upstream failure")

        self.received_question = question
        self.received_top_k = top_k

        return {
            "question": question,
            "answer": (
                "Multi-head attention uses multiple "
                "attention heads. [S1]"
            ),
            "model": "test-model",
            "retrieved_count": 1,
            "sources": [
                {
                    "reference": "[S1]",
                    "source": "sample.pdf",
                    "page": 3,
                    "chunk_index": 5,
                    "score": 0.91,
                    "cited": True,
                }
            ],
        }

    def ingest_pdf(self, pdf_path: Path):

        self.received_filename = pdf_path.name

        assert pdf_path.exists()

        return {
            "source": pdf_path.name,
            "pages_extracted": 1,
            "chunks_created": 3,
            "records_upserted": 3,
            "namespace": "test-namespace",
        }


@pytest.fixture
def setup_client():

    service = FakeRAGService()

    app = create_app(rag_service=service)

    with TestClient(app) as client:

        yield client, service


def test_health_endpoint(setup_client):

    client, _ = setup_client

    response = client.get("/health")

    assert response.status_code == 200

    assert response.json()["status"] == "ok"


def test_ask_endpoint_success(setup_client):

    client, service = setup_client

    response = client.post(
        "/ask",
        json={
            "question": "What is multi-head attention?",
            "top_k": 3,
        },
    )

    assert response.status_code == 200

    assert response.json()["question"] == (
        "What is multi-head attention?"
    )

    assert response.json()["retrieved_count"] == 1

    assert response.json()["sources"][0]["page"] == 3

    assert service.received_question == (
        "What is multi-head attention?"
    )


def test_empty_question_is_rejected(setup_client):

    client, _ = setup_client

    response = client.post(
        "/ask",
        json={
            "question": "   ",
            "top_k": 3,
        },
    )

    assert response.status_code == 422


def test_invalid_top_k_is_rejected(setup_client):

    client, _ = setup_client

    response = client.post(
        "/ask",
        json={
            "question": "Explain attention",
            "top_k": 100,
        },
    )

    assert response.status_code == 422


def test_ingest_endpoint_success(setup_client):

    client, service = setup_client

    response = client.post(
        "/ingest",
        files={
            "file": (
                "sample.pdf",
                b"%PDF-simulated-content",
                "application/pdf",
            )
        },
    )

    assert response.status_code == 201

    assert response.json()["source"] == "sample.pdf"

    assert response.json()["chunks_created"] == 3

    assert service.received_filename == "sample.pdf"


def test_non_pdf_upload_is_rejected(setup_client):

    client, _ = setup_client

    response = client.post(
        "/ingest",
        files={
            "file": (
                "notes.txt",
                b"This is a text file.",
                "text/plain",
            )
        },
    )

    assert response.status_code == 400


def test_large_upload_is_rejected(
    setup_client,
    monkeypatch,
):

    client, _ = setup_client

    monkeypatch.setattr(
        routes,
        "MAX_UPLOAD_SIZE_BYTES",
        10,
    )

    response = client.post(
        "/ingest",
        files={
            "file": (
                "large.pdf",
                b"0123456789ABC",
                "application/pdf",
            )
        },
    )

    assert response.status_code == 413


def test_upstream_failure_returns_502(setup_client):

    client, service = setup_client

    service.fail_on_ask = True

    response = client.post(
        "/ask",
        json={
            "question": "What is attention?",
            "top_k": 3,
        },
    )

    assert response.status_code == 502
