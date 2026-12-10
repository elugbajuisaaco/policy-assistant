"""Import-safe FastAPI application for the Company Policy Q&A Assistant."""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Callable, Protocol

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.answering import (
    AnswerResult,
    LocalEvidenceAnswerService,
    GeminiConfigurationError,
    GeminiProviderError,
    InvalidAnswerGenerationOutput,
)
from app.ingestion import load_policy_chunks
from app.retrieval import PolicyRetriever
from app.schemas import AskRequest, AskResponse, CitationResponse, HealthResponse

DEFAULT_PORT = 8000


class AnswerService(Protocol):
    """Interface required by the API application."""

    def answer(self, question: str) -> AnswerResult:
        """Return an answer result for the original question."""


def _create_default_service() -> AnswerService:
    """Build the production RAG service from policies relative to this project."""
    project_root = Path(__file__).resolve().parents[1]
    chunks = load_policy_chunks(project_root / "policies")
    retriever = PolicyRetriever(chunks)
    return LocalEvidenceAnswerService(retriever)


def create_app(
    answer_service: AnswerService | None = None,
    service_factory: Callable[[], AnswerService] | None = None,
) -> FastAPI:
    """Create the API and lazily initialize its default answer service."""
    application = FastAPI(title="Kestrel Nova Company Policy Q&A")
    cached_service = answer_service
    factory = service_factory or _create_default_service
    service_lock = threading.Lock()

    def get_service() -> AnswerService:
        nonlocal cached_service
        if cached_service is None:
            with service_lock:
                if cached_service is None:
                    cached_service = factory()
                    if cached_service is None:
                        raise RuntimeError("The answer service factory returned no service.")
        return cached_service

    @application.exception_handler(RequestValidationError)
    async def validation_error_handler(
        _request: Request,
        _exception: RequestValidationError,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={
                "error": (
                    "Invalid request: question must be a non-empty string "
                    "of at most 1000 characters."
                )
            },
        )

    @application.exception_handler(GeminiConfigurationError)
    async def configuration_error_handler(
        _request: Request,
        _exception: GeminiConfigurationError,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=500,
            content={"error": "Answer service configuration is unavailable."},
        )

    @application.exception_handler(GeminiProviderError)
    async def provider_error_handler(
        _request: Request,
        _exception: GeminiProviderError,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=500,
            content={"error": "Answer generation service is unavailable."},
        )

    @application.exception_handler(InvalidAnswerGenerationOutput)
    async def invalid_output_error_handler(
        _request: Request,
        _exception: InvalidAnswerGenerationOutput,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=500,
            content={"error": "Answer generation returned invalid output."},
        )

    @application.exception_handler(Exception)
    async def internal_error_handler(
        _request: Request,
        _exception: Exception,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=500,
            content={"error": "Internal server error."},
        )

    @application.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(status="ok")

    @application.post("/ask", response_model=AskResponse)
    def ask(request: AskRequest) -> AskResponse:
        result = get_service().answer(request.question)
        return AskResponse(
            question=request.question,
            answered=result.answered,
            answer=result.answer,
            citations=[
                CitationResponse(
                    doc_id=citation.doc_id,
                    section=citation.section,
                    quote=citation.quote,
                )
                for citation in result.citations
            ],
        )

    return application


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=int(os.getenv("PORT", str(DEFAULT_PORT))),
    )
