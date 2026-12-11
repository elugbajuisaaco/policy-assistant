import json
from pathlib import Path
from typing import Sequence

import pytest

from app.answering import (
    DEFAULT_GEMINI_MODEL,
    REFUSAL_ANSWER,
    AnswerCitation,
    AnswerResult,
    GeminiAnswerService,
    GeminiConfigurationError,
    GeminiProviderError,
    InvalidAnswerGenerationOutput,
    LocalEvidenceAnswerService,
)
from app.ingestion import load_policy_chunks
from app.retrieval import RetrievalResult

POLICIES_DIR = Path(__file__).resolve().parents[1] / "policies"
POLICY_CHUNKS = load_policy_chunks(POLICIES_DIR)


class FakeResponse:
    def __init__(self, text: str | None) -> None:
        self.text = text


class FakeModels:
    def __init__(self, responses: Sequence[str | Exception]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, object]] = []

    def generate_content(
        self,
        *,
        model: str,
        contents: str,
        config: dict[str, object],
    ) -> FakeResponse:
        self.calls.append({"model": model, "contents": contents, "config": config})
        if not self.responses:
            raise AssertionError("Unexpected Gemini generation request.")
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return FakeResponse(response)


class FakeClient:
    def __init__(self, responses: Sequence[str | Exception]) -> None:
        self.models = FakeModels(responses)


class FakeRetriever:
    def __init__(
        self,
        results_by_question: dict[str, Sequence[RetrievalResult]],
        default_results: Sequence[RetrievalResult] = (),
    ) -> None:
        self.results_by_question = results_by_question
        self.default_results = list(default_results)
        self.calls: list[str] = []

    def retrieve(self, question: str) -> list[RetrievalResult]:
        self.calls.append(question)
        return list(self.results_by_question.get(question, self.default_results))


def _result(
    chunk_id: str,
    doc_id: str,
    section: str,
    text: str,
    title: str = "Source section",
) -> RetrievalResult:
    return RetrievalResult(
        text=text,
        doc_id=doc_id,
        section=section,
        title=title,
        source_file=f"{doc_id}.md",
        chunk_id=chunk_id,
        distance=0.1,
    )


def _policy_result(doc_id: str, section: str) -> RetrievalResult:
    chunk = next(
        item
        for item in POLICY_CHUNKS
        if item.doc_id == doc_id and item.section == section
    )
    return _result(
        f"{doc_id}-section-{section}",
        chunk.doc_id,
        chunk.section,
        chunk.text,
        chunk.title,
    )


def _decomposition(*subquestions: str) -> str:
    return json.dumps({"subquestions": list(subquestions)})


def _part(
    index: int,
    answer: str,
    *citations: tuple[str, str],
) -> dict[str, object]:
    return {
        "subquestion_index": index,
        "answer": answer,
        "citations": [
            {"chunk_id": chunk_id, "quote": quote}
            for chunk_id, quote in citations
        ],
    }


def _answer(*parts: dict[str, object], answered: bool = True) -> str:
    return json.dumps({"answered": answered, "parts": list(parts)})


def _service(
    retriever: FakeRetriever,
    responses: Sequence[str | Exception],
    *,
    model_name: str | None = None,
) -> tuple[GeminiAnswerService, FakeClient]:
    client = FakeClient(responses)
    service = GeminiAnswerService(
        retriever, client=client, model_name=model_name  # type: ignore[arg-type]
    )
    return service, client


def _refusal() -> AnswerResult:
    return AnswerResult(False, REFUSAL_ANSWER, [])


def test_supported_single_part_question_returns_answer_with_verified_citation() -> None:
    source = _policy_result("01_annual_leave_policy", "3")
    quote = "Full-time employees receive **20 working days**"
    question = "How much annual leave do full-time employees receive?"
    retriever = FakeRetriever({question: [source]})
    service, _ = _service(
        retriever,
        [
            _decomposition(question),
            _answer(
                _part(
                    0,
                    "They receive 20 working days per year.",
                    (source.chunk_id, quote),
                )
            ),
        ],
    )

    result = service.answer(question)

    assert result.answered is True
    assert result.answer == "They receive 20 working days per year."
    assert result.citations == [
        AnswerCitation("01_annual_leave_policy", "3", quote)
    ]


def test_compound_question_is_decomposed_and_answered_per_subquestion() -> None:
    entitlement = _policy_result("01_annual_leave_policy", "3")
    eligibility = _policy_result("01_annual_leave_policy", "2")
    entitlement_quote = (
        "- Full-time employees receive **20 working days** of paid annual leave "
        "per calendar year after completing probation."
    )
    eligibility_quote = (
        "All permanent employees are entitled to annual leave. Employees on "
        "probation (the first **3 months** of employment) earn leave but may "
        "only take it with written approval from their line manager."
    )
    subquestions = (
        "How many annual leave days do full-time employees receive?",
        "Who is eligible for annual leave?",
    )
    retriever = FakeRetriever(
        {subquestions[0]: [entitlement], subquestions[1]: [eligibility]}
    )
    service, _ = _service(
        retriever,
        [
            _decomposition(*subquestions),
            _answer(
                _part(
                    0,
                    "Full-time employees receive 20 working days per calendar year "
                    "after completing probation.",
                    (entitlement.chunk_id, entitlement_quote),
                ),
                _part(
                    1,
                    "All permanent employees are eligible. Employees on probation "
                    "earn leave but need written line manager approval to take it.",
                    (eligibility.chunk_id, eligibility_quote),
                ),
            ),
        ],
    )

    result = service.answer("How much leave do I get and who is eligible?")

    assert retriever.calls == list(subquestions)
    assert result.answer == (
        "Full-time employees receive 20 working days per calendar year after "
        "completing probation.\nAll permanent employees are eligible. Employees "
        "on probation earn leave but need written line manager approval to take it."
    )
    assert [citation.quote for citation in result.citations] == [
        entitlement_quote,
        eligibility_quote,
    ]


def test_question_11_returns_separately_verified_citations() -> None:
    accommodation = _policy_result("04_business_travel_policy", "4")
    approval = _policy_result("05_expense_reimbursement_policy", "3")
    accommodation_quote = "- Domestic hotels: maximum **NGN 80,000 per night**."
    approval_quote = (
        "- Items up to NGN 50,000: line manager approval.\n"
        "- Items **above NGN 50,000**: line manager **and** Finance approval."
    )
    first = "Is NGN 70,000 within the domestic hotel accommodation limit?"
    second = "Who must approve this expense claim?"
    retriever = FakeRetriever({first: [accommodation], second: [approval]})
    service, client = _service(
        retriever,
        [
            _decomposition(first, second),
            _answer(
                _part(
                    0,
                    "The domestic hotel limit is NGN 80,000 per night.",
                    (accommodation.chunk_id, accommodation_quote),
                ),
                _part(
                    1,
                    "The claim requires line manager and Finance approval.",
                    (approval.chunk_id, approval_quote),
                ),
            ),
        ],
    )

    result = service.answer(
        "Is NGN 70,000 within the domestic hotel limit, and who approves the claim?"
    )
    prompt = str(client.models.calls[-1]["contents"])

    assert result.answered is True
    assert retriever.calls == [first, second]
    assert [(citation.doc_id, citation.section) for citation in result.citations] == [
        ("04_business_travel_policy", "4"),
        ("05_expense_reimbursement_policy", "3"),
    ]
    assert [citation.quote for citation in result.citations] == [
        accommodation_quote,
        approval_quote,
    ]
    assert accommodation.chunk_id in prompt
    assert approval.chunk_id in prompt


def test_question_12_returns_separately_verified_citations() -> None:
    repayment = _policy_result("07_learning_and_development_policy", "4")
    unused_leave = _policy_result("01_annual_leave_policy", "6")
    repayment_quote = (
        "If the company pays for a single course or certification costing "
        "**more than NGN 200,000**, and the employee resigns within "
        "**12 months** of completing it, the employee must repay **50%** of "
        "the cost."
    )
    unused_leave_quote = (
        "When employment ends, any accrued but unused annual leave for the "
        "current year is **paid out at the employee's basic daily rate** in "
        "the final salary."
    )
    first = "What repayment applies to the certification?"
    second = "What happens to unused annual leave?"
    retriever = FakeRetriever({first: [repayment], second: [unused_leave]})
    service, client = _service(
        retriever,
        [
            _decomposition(first, second),
            _answer(
                _part(
                    0,
                    "For a course or certification costing more than NGN 200,000, "
                    "resignation within 12 months of completion requires repaying "
                    "50% of its cost.",
                    (repayment.chunk_id, repayment_quote),
                ),
                _part(
                    1,
                    "Accrued unused leave is paid out at the basic daily rate.",
                    (unused_leave.chunk_id, unused_leave_quote),
                ),
            ),
        ],
    )

    result = service.answer(
        "What do I repay for a certification and what happens to unused annual leave?"
    )
    prompt = str(client.models.calls[-1]["contents"])

    assert result.answered is True
    assert retriever.calls == [first, second]
    assert [(citation.doc_id, citation.section) for citation in result.citations] == [
        ("07_learning_and_development_policy", "4"),
        ("01_annual_leave_policy", "6"),
    ]
    assert [citation.quote for citation in result.citations] == [
        repayment_quote,
        unused_leave_quote,
    ]
    assert repayment.chunk_id in prompt
    assert unused_leave.chunk_id in prompt


def test_shared_chunk_supports_both_subquestions_and_citations_deduplicate() -> None:
    source = _policy_result("01_annual_leave_policy", "2")
    shared_quote = (
        "All permanent employees are entitled to annual leave. Employees on "
        "probation (the first **3 months** of employment) earn leave but may "
        "only take it with written approval from their line manager."
    )
    first = "Who is entitled to annual leave?"
    second = "What approval do probationary employees need to take leave?"
    retriever = FakeRetriever({first: [source], second: [source, source]})
    service, client = _service(
        retriever,
        [
            _decomposition(first, second),
            _answer(
                _part(
                    0,
                    "All permanent employees are entitled to annual leave.",
                    (source.chunk_id, shared_quote),
                ),
                _part(
                    1,
                    "Employees on probation can take leave only with written "
                    "approval from their line manager.",
                    (source.chunk_id, shared_quote),
                ),
            ),
        ],
    )

    result = service.answer("first part and second part")
    prompt = str(client.models.calls[-1]["contents"])

    assert result.answered is True
    assert prompt.count(f'"chunk_id": "{source.chunk_id}"') == 2
    assert len(result.citations) == 1
    assert result.citations[0].quote == shared_quote


def test_chunk_retrieved_for_only_one_subquestion_cannot_support_both_parts() -> None:
    source = _result("shared", "HR-01", "3", "20 working days")
    first, second = "first part", "second part"
    retriever = FakeRetriever({first: [source], second: []})
    service, _ = _service(
        retriever,
        [
            _decomposition(first, second),
            _answer(
                _part(0, "First answer.", ("shared", "20 working days")),
                _part(1, "Second answer.", ("shared", "20 working days")),
            ),
        ],
    )

    assert service.answer("first part and second part") == _refusal()


def test_citation_available_only_to_subquestion_zero_cannot_support_subquestion_one() -> None:
    first_source = _result("first-only", "HR-01", "3", "20 working days")
    second_source = _result("second-only", "HR-02", "1", "10 paid sick days")
    first, second = "first part", "second part"
    retriever = FakeRetriever({first: [first_source], second: [second_source]})
    service, _ = _service(
        retriever,
        [
            _decomposition(first, second),
            _answer(
                _part(0, "First answer.", ("first-only", "20 working days")),
                _part(1, "Second answer.", ("first-only", "20 working days")),
            ),
        ],
    )

    assert service.answer("first part and second part") == _refusal()


@pytest.mark.parametrize(
    "parts",
    [
        [_part(0, "Only the first part.", ("first", "evidence"))],
        [
            _part(0, "First answer.", ("first", "evidence")),
            _part(0, "Duplicate index.", ("first", "evidence")),
        ],
        [
            _part(0, "First answer.", ("first", "evidence")),
            _part(2, "Out of range.", ("second", "evidence")),
        ],
    ],
    ids=["missing-index", "duplicate-index", "out-of-range-index"],
)
def test_invalid_subquestion_indexes_refuse_the_whole_answer(
    parts: list[dict[str, object]],
) -> None:
    first, second = "first part", "second part"
    retriever = FakeRetriever(
        {
            first: [_result("first", "HR-01", "1", "evidence")],
            second: [_result("second", "HR-02", "1", "evidence")],
        }
    )
    service, _ = _service(retriever, [_decomposition(first, second), _answer(*parts)])

    assert service.answer("first and second") == _refusal()


def test_part_without_citations_refuses_the_whole_answer() -> None:
    source = _result("source", "HR-01", "1", "source text")
    service, _ = _service(
        FakeRetriever({"question": [source]}),
        [_decomposition("question"), _answer(_part(0, "An answer."))],
    )

    assert service.answer("question") == _refusal()


def test_altered_quote_in_any_part_refuses_the_whole_answer() -> None:
    first = _result("first", "HR-01", "1", "Exact source text.")
    second = _result("second", "HR-02", "1", "Another exact source.")
    service, _ = _service(
        FakeRetriever({"part 1": [first], "part 2": [second]}),
        [
            _decomposition("part 1", "part 2"),
            _answer(
                _part(0, "First answer.", ("first", "Exact source text.")),
                _part(1, "Second answer.", ("second", "Another altered quote.")),
            ),
        ],
    )

    assert service.answer("part 1 and part 2") == _refusal()


def test_invalid_evidence_in_one_part_rejects_complete_response() -> None:
    first = _result("first", "HR-01", "1", "First evidence.")
    second = _result("second", "HR-02", "1", "Second evidence.")
    service, _ = _service(
        FakeRetriever({"part 1": [first], "part 2": [second]}),
        [
            _decomposition("part 1", "part 2"),
            _answer(
                _part(0, "First answer.", ("first", "First evidence.")),
                _part(1, "Second answer.", ("invented", "Second evidence.")),
            ),
        ],
    )

    assert service.answer("part 1 and part 2") == _refusal()


def test_exact_citation_metadata_is_derived_from_retrieved_source() -> None:
    source = _result("real-id", "HR-04", "2", "10 working days of paternity leave")
    service, _ = _service(
        FakeRetriever({"How long?": [source]}),
        [
            _decomposition("How long?"),
            json.dumps(
                {
                    "answered": True,
                    "parts": [
                        {
                            "subquestion_index": 0,
                            "answer": "10 working days.",
                            "citations": [
                                {
                                    "chunk_id": "real-id",
                                    "doc_id": "MODEL-INVENTED",
                                    "section": "999",
                                    "quote": "10 working days",
                                }
                            ],
                        }
                    ],
                }
            ),
        ],
    )

    citation = service.answer("How long?").citations[0]

    assert citation == AnswerCitation("HR-04", "2", "10 working days")


def test_fabricated_chunk_id_is_rejected() -> None:
    source = _result("real-id", "HR-01", "3", "Exact source text.")
    service, _ = _service(
        FakeRetriever({"question": [source]}),
        [
            _decomposition("question"),
            _answer(_part(0, "An answer.", ("not-retrieved", "Exact source text."))),
        ],
    )

    assert service.answer("question") == _refusal()


def test_explicit_model_refusal_returns_standard_refusal() -> None:
    service, _ = _service(
        FakeRetriever({"unknown": []}),
        [_decomposition("unknown"), _answer(answered=False)],
    )

    assert service.answer("unknown") == _refusal()


@pytest.mark.parametrize(
    "question",
    [
        "Can I bring my dog to the office?",
        "What pension does the company provide?",
        "When do my stock options vest?",
    ],
)
def test_unsupported_policy_topics_are_refused(question: str) -> None:
    nearest = _result("nearest", "HR-01", "1", "Policy purpose text.")
    service, _ = _service(
        FakeRetriever({question: [nearest]}),
        [_decomposition(question), _answer(answered=False)],
    )

    assert service.answer(question) == _refusal()


def test_invalid_decomposition_json_falls_back_to_original_question() -> None:
    question = "How much annual leave do full-time employees receive?"
    source = _result("leave", "HR-01", "3", "Full-time employees receive 20 days.")
    service, _ = _service(
        FakeRetriever({question: [source]}),
        [
            "not valid json",
            _answer(_part(0, "20 days.", ("leave", "20 days"))),
        ],
    )

    result = service.answer(question)

    assert result.answered is True
    assert service.retriever.calls == [question]


def test_malformed_final_answer_json_raises_output_exception() -> None:
    service, _ = _service(
        FakeRetriever({"question": []}),
        [_decomposition("question"), "not valid json"],
    )

    with pytest.raises(
        InvalidAnswerGenerationOutput,
        match="malformed answer-generation JSON",
    ):
        service.answer("question")


def test_provider_exceptions_are_wrapped_without_raw_details() -> None:
    service, _ = _service(
        FakeRetriever({}),
        [RuntimeError("sensitive provider details")],
    )

    with pytest.raises(GeminiProviderError, match="question decomposition") as error:
        service.answer("question")

    assert "sensitive provider details" not in str(error.value)


def test_missing_api_key_is_detected_for_real_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.answering as answering

    monkeypatch.setattr(answering, "load_dotenv", lambda: False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with pytest.raises(GeminiConfigurationError, match="GEMINI_API_KEY is required"):
        GeminiAnswerService(FakeRetriever({}))  # type: ignore[arg-type]


def test_injected_mock_client_does_not_require_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.answering as answering

    monkeypatch.setattr(answering, "load_dotenv", lambda: False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    service = GeminiAnswerService(
        FakeRetriever({}),  # type: ignore[arg-type]
        client=FakeClient([]),
    )

    assert service.model_name == DEFAULT_GEMINI_MODEL


def test_model_name_can_be_configured_from_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.answering as answering

    monkeypatch.setattr(answering, "load_dotenv", lambda: False)
    monkeypatch.setenv("GEMINI_MODEL", "test-model")

    service = GeminiAnswerService(
        FakeRetriever({}),  # type: ignore[arg-type]
        client=FakeClient([]),
    )

    assert service.model_name == "test-model"


def test_empty_and_overlong_subquestions_fall_back_to_original() -> None:
    question = "one original question"
    source = _result("source", "HR-01", "3", "Some evidence.")
    for decomposed in (
        json.dumps({"subquestions": ["", "other"]}),
        json.dumps({"subquestions": ["x" * 401]}),
        json.dumps({"subquestions": ["one", "two", "three", "four", "five"]}),
    ):
        retriever = FakeRetriever({question: [source]})
        service, _ = _service(
            retriever,
            [
                decomposed,
                _answer(_part(0, "Some answer.", ("source", "Some evidence."))),
            ],
        )

        assert service.answer(question).answered is True
        assert retriever.calls == [question]


def test_equivalent_subquestions_are_deduplicated() -> None:
    source = _result("source", "HR-01", "3", "Some evidence.")
    retriever = FakeRetriever({"How much leave?": [source]})
    service, _ = _service(
        retriever,
        [
            _decomposition("How much leave?", "  HOW MUCH LEAVE "),
            _answer(
                _part(0, "Some answer.", ("source", "Some evidence."))
            ),
        ],
    )

    service.answer("How much leave?")

    assert retriever.calls == ["How much leave?"]


def test_empty_original_question_is_rejected() -> None:
    service, _ = _service(FakeRetriever({}), [])

    with pytest.raises(ValueError, match="question must be a non-empty string"):
        service.answer("  ")


def test_local_answer_returns_exact_policy_excerpt_and_metadata() -> None:
    source = _policy_result("01_annual_leave_policy", "3")
    question = "How many days of annual leave do I get after probation?"
    retriever = FakeRetriever({question: [source]})
    service = LocalEvidenceAnswerService(retriever)  # type: ignore[arg-type]

    result = service.answer(question)

    assert result.answered is True
    assert result.answer == source.text.strip()
    assert result.citations == [
        AnswerCitation(source.doc_id, source.section, source.text.strip())
    ]


def test_local_answer_refuses_compound_question_if_any_part_is_unsupported() -> None:
    source = _policy_result("01_annual_leave_policy", "3")
    question = "How much annual leave do I get, and what is my pension contribution?"
    first = "How much annual leave do I get"
    second = "what is my pension contribution"
    retriever = FakeRetriever({first: [source], second: [source]})
    service = LocalEvidenceAnswerService(retriever)  # type: ignore[arg-type]

    result = service.answer(question)

    assert retriever.calls == [first, second]
    assert result == _refusal()


def test_local_answer_supports_compound_question_with_separate_evidence() -> None:
    accommodation = _policy_result("04_business_travel_policy", "4")
    approval = _policy_result("05_expense_reimbursement_policy", "3")
    first = (
        "I stayed in a hotel costing NGN 70,000 per night on a domestic work trip. "
        "Is that within the limit"
    )
    second = "who needs to approve my claim"
    question = (
        "I stayed in a hotel costing NGN 70,000 per night on a domestic work trip. "
        "Is that within the limit, and who needs to approve my claim?"
    )
    retriever = FakeRetriever({first: [accommodation], second: [approval]})
    service = LocalEvidenceAnswerService(retriever)  # type: ignore[arg-type]

    result = service.answer(question)

    assert result.answered is True
    assert [citation.doc_id for citation in result.citations] == [
        "04_business_travel_policy",
        "05_expense_reimbursement_policy",
    ]
    assert all(
        citation.quote in next(
            chunk.text
            for chunk in POLICY_CHUNKS
            if chunk.doc_id == citation.doc_id and chunk.section == citation.section
        )
        for citation in result.citations
    )


def test_local_compound_claim_question_selects_expense_approval_policy() -> None:
    all_policy_results = [
        _result(
            chunk.doc_id + "-" + chunk.section,
            chunk.doc_id,
            chunk.section,
            chunk.text,
            chunk.title,
        )
        for chunk in POLICY_CHUNKS
    ]
    question = (
        "I stayed in a hotel costing NGN 70,000 per night on a domestic work trip. "
        "Is that within the limit, and who needs to approve my claim?"
    )
    service = LocalEvidenceAnswerService(  # type: ignore[arg-type]
        FakeRetriever({}, default_results=all_policy_results)
    )

    result = service.answer(question)

    assert result.answered is True
    assert ("04_business_travel_policy", "4") in {
        (citation.doc_id, citation.section) for citation in result.citations
    }
    assert ("05_expense_reimbursement_policy", "3") in {
        (citation.doc_id, citation.section) for citation in result.citations
    }


def test_local_answer_resolves_pronoun_in_compound_question() -> None:
    source = _policy_result("01_annual_leave_policy", "5")
    first = "How many unused leave days can I carry over into next year"
    second = "when do I have to use them"
    combined = f"{first} {second}"
    retriever = FakeRetriever({first: [source], combined: [source]})
    service = LocalEvidenceAnswerService(retriever)  # type: ignore[arg-type]

    result = service.answer(f"{first}, and {second}?")

    assert result.answered is True
    assert retriever.calls == [first, combined]
    assert result.citations == [
        AnswerCitation(source.doc_id, source.section, source.text.strip())
    ]


@pytest.mark.parametrize(
    ("question", "doc_id", "section"),
    [
        (
            "Which days am I expected to be in the office?",
            "03_remote_and_hybrid_work_policy",
            "1",
        ),
        (
            "How far in advance do I need to request an international trip?",
            "04_business_travel_policy",
            "2",
        ),
    ],
)
def test_local_answer_selects_evidence_for_required_topics(
    question: str,
    doc_id: str,
    section: str,
) -> None:
    source = _policy_result(doc_id, section)
    service = LocalEvidenceAnswerService(  # type: ignore[arg-type]
        FakeRetriever({question: [source]})
    )

    result = service.answer(question)

    assert result.answered is True
    assert result.citations[0].doc_id == doc_id
    assert result.citations[0].section == section


def test_local_answer_refuses_unrelated_retrieved_content() -> None:
    source = _policy_result("01_annual_leave_policy", "3")
    question = "What is the pension contribution percentage?"
    service = LocalEvidenceAnswerService(  # type: ignore[arg-type]
        FakeRetriever({question: [source]})
    )

    assert service.answer(question) == _refusal()
