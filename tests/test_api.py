import builtins
import importlib
from typing import Any

import pytest
from fastapi.testclient import TestClient

import app.main as main_module
from app.answering import (
    AnswerCitation,
    AnswerResult,
    GeminiConfigurationError,
    GeminiProviderError,
    InvalidAnswerGenerationOutput,
    LocalEvidenceAnswerService,
)
from app.retrieval import RetrievalResult


class FakeAnswerService:
    def __init__(
        self,
        result: AnswerResult | None = None,
        error: Exception | None = None,
    ) -> None:
        self.result = result or AnswerResult(
            answered=True,
            answer="The supported answer.",
            citations=[AnswerCitation("08_parental_leave_policy", "2", "Exact source.")],
        )
        self.error = error
        self.questions: list[str] = []

    def answer(self, question: str) -> AnswerResult:
        self.questions.append(question)
        if self.error is not None:
            raise self.error
        return self.result


def _client(
    answer_service: FakeAnswerService | None = None,
    *,
    service_factory: Any = None,
    raise_server_exceptions: bool = False,
) -> TestClient:
    application = main_module.create_app(
        answer_service=answer_service,
        service_factory=service_factory,
    )
    return TestClient(
        application,
        raise_server_exceptions=raise_server_exceptions,
    )


def test_health_returns_200_and_exact_json_body() -> None:
    response = _client().get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    assert response.headers["content-type"].startswith("application/json")


def test_ask_returns_success_structure_and_mapped_citations() -> None:
    service = FakeAnswerService()

    response = _client(service).post(
        "/ask",
        json={"question": "How much paternity leave do I get?"},
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/json")
    assert response.json() == {
        "question": "How much paternity leave do I get?",
        "answered": True,
        "answer": "The supported answer.",
        "citations": [
            {
                "doc_id": "08_parental_leave_policy",
                "section": "2",
                "quote": "Exact source.",
            }
        ],
    }
    assert response.json()["citations"]


def test_ask_returns_refusal_with_no_citations() -> None:
    service = FakeAnswerService(
        AnswerResult(
            answered=False,
            answer="The policy documents do not contain information about this.",
            citations=[],
        )
    )

    response = _client(service).post(
        "/ask",
        json={"question": "Can I bring my dog to the office?"},
    )

    assert response.status_code == 200
    assert response.json() == {
        "question": "Can I bring my dog to the office?",
        "answered": False,
        "answer": "The policy documents do not contain information about this.",
        "citations": [],
    }


def test_original_question_is_preserved_exactly() -> None:
    service = FakeAnswerService()
    original = "  How much paternity leave do I get? \n"

    response = _client(service).post("/ask", json={"question": original})

    assert response.json()["question"] == original
    assert service.questions == [original]


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"question": None},
        {"question": ""},
        {"question": " \n\t "},
        {"question": 123},
        {"question": ["not", "a", "string"]},
        {"question": "x" * 1001},
    ],
    ids=[
        "missing",
        "null",
        "empty",
        "whitespace",
        "integer",
        "array",
        "over-1000-characters",
    ],
)
def test_invalid_questions_use_custom_validation_error(payload: dict[str, object]) -> None:
    response = _client().post("/ask", json=payload)

    assert response.status_code == 422
    assert response.headers["content-type"].startswith("application/json")
    assert response.json() == {
        "error": (
            "Invalid request: question must be a non-empty string "
            "of at most 1000 characters."
        )
    }
    assert "detail" not in response.json()


@pytest.mark.parametrize(
    ("error", "expected_message"),
    [
        (GeminiConfigurationError("missing key"), "Answer service configuration is unavailable."),
        (GeminiProviderError("private provider details"), "Answer generation service is unavailable."),
        (
            InvalidAnswerGenerationOutput("raw model response"),
            "Answer generation returned invalid output.",
        ),
    ],
)
def test_gemini_errors_return_safe_json(
    error: Exception,
    expected_message: str,
) -> None:
    response = _client(FakeAnswerService(error=error)).post(
        "/ask",
        json={"question": "A valid question"},
    )

    assert response.status_code == 500
    assert response.headers["content-type"].startswith("application/json")
    assert response.json() == {"error": expected_message}
    assert "detail" not in response.json()
    assert "private provider details" not in response.text


def test_unexpected_internal_errors_return_safe_json() -> None:
    response = _client(
        FakeAnswerService(error=RuntimeError("secret internal details"))
    ).post("/ask", json={"question": "A valid question"})

    assert response.status_code == 500
    assert response.json() == {"error": "Internal server error."}
    assert "secret internal details" not in response.text


def test_service_initialization_is_lazy_until_first_ask() -> None:
    service = FakeAnswerService()
    factory_calls: list[str] = []

    def factory() -> FakeAnswerService:
        factory_calls.append("called")
        return service

    client = _client(service_factory=factory)

    assert factory_calls == []
    assert client.get("/health").json() == {"status": "ok"}
    assert factory_calls == []
    assert client.post("/ask", json={"question": "First question"}).status_code == 200
    assert factory_calls == ["called"]


def test_initialized_service_is_reused_across_requests() -> None:
    service = FakeAnswerService()
    factory_calls: list[str] = []

    def factory() -> FakeAnswerService:
        factory_calls.append("called")
        return service

    client = _client(service_factory=factory)
    first = client.post("/ask", json={"question": "First question"})
    second = client.post("/ask", json={"question": "Second question"})

    assert first.status_code == second.status_code == 200
    assert factory_calls == ["called"]
    assert service.questions == ["First question", "Second question"]


def test_health_works_without_gemini_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    response = _client().get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_missing_gemini_configuration_on_lazy_initialization_is_safe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        main_module,
        "_create_default_service",
        lambda: (_ for _ in ()).throw(GeminiConfigurationError("missing key")),
    )
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    client = TestClient(main_module.create_app(), raise_server_exceptions=False)

    response = client.post("/ask", json={"question": "A valid question"})

    assert response.status_code == 500
    assert response.json() == {
        "error": "Answer service configuration is unavailable."
    }


def test_app_import_does_not_load_models_or_initialize_gemini(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_import = builtins.__import__
    forbidden_roots = {"sentence_transformers", "chromadb", "google"}

    def guarded_import(name: str, *args: object, **kwargs: object) -> object:
        if name.split(".", maxsplit=1)[0] in forbidden_roots:
            raise AssertionError(f"Unexpected eager import: {name}")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    reloaded = importlib.reload(main_module)
    response = TestClient(reloaded.app).get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_default_service_uses_local_evidence_answering(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = RetrievalResult(
        text="Employees receive 20 working days of annual leave.",
        doc_id="01_annual_leave_policy",
        section="3",
        title="Entitlement",
        source_file="01_annual_leave_policy.md",
        chunk_id="annual-leave-3",
        distance=0.1,
    )

    class LocalRetriever:
        def __init__(self, _chunks: list[object]) -> None:
            pass

        def retrieve(self, _question: str) -> list[RetrievalResult]:
            return [source]

    monkeypatch.setattr(main_module, "load_policy_chunks", lambda _path: [object()])
    monkeypatch.setattr(main_module, "PolicyRetriever", LocalRetriever)

    service = main_module._create_default_service()
    assert isinstance(service, LocalEvidenceAnswerService)

    response = TestClient(main_module.create_app(answer_service=service)).post(
        "/ask",
        json={"question": "How many days of annual leave do employees receive?"},
    )

    assert response.status_code == 200
    assert response.json()["answered"] is True
    assert response.json()["citations"] == [
        {
            "doc_id": source.doc_id,
            "section": source.section,
            "quote": source.text,
        }
    ]
