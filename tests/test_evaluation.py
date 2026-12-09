import csv
import json
from pathlib import Path
from typing import Iterator

import httpx
import pytest

from evaluation.run_evaluation import (
    DEFAULT_TIMEOUT_SECONDS,
    OUTCOMES,
    RESULT_COLUMNS,
    EvaluationError,
    EvaluationQuestion,
    HumanGrade,
    collect_human_grades,
    fetch_and_save,
    load_pending_results,
    load_questions,
    load_rubric,
    summarize_outcomes,
    validate_outcome,
    write_results_csv,
)

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS_PATH = ROOT / "evaluation" / "test_questions.csv"
RUBRIC_PATH = ROOT / "evaluation" / "reference_rubric.json"

EXPECTED_QUESTIONS = [
    "How many days of annual leave do I get after my probation ends?",
    "How many unused leave days can I carry over into next year, and when do I have to use them?",
    "When do I need a medical certificate for sick leave?",
    "Which days am I expected to be in the office?",
    "How far in advance do I need to request an international trip?",
    "What is the deadline for submitting an expense claim?",
    "I lost my work laptop. What should I do?",
    "What is my yearly budget for training and courses?",
    "How much paternity leave do I get?",
    "A supplier sent me a gift worth NGN 25,000. Can I keep it?",
    "I stayed in a hotel costing NGN 70,000 per night on a domestic work trip. Is that within the limit, and who needs to approve my claim?",
    "The company paid NGN 300,000 for my certification. If I resign 8 months after finishing it, what do I owe, and what happens to my unused annual leave?",
    "What percentage of my salary does the company contribute to my pension?",
    "Can I bring my dog to the office?",
    "What is the vesting schedule for employee stock options?",
]

EXPECTED_SOURCES = {
    "1": [("01_annual_leave_policy", "2"), ("01_annual_leave_policy", "3")],
    "2": [("01_annual_leave_policy", "5")],
    "3": [("02_sick_leave_policy", "3")],
    "4": [("03_remote_and_hybrid_work_policy", "1")],
    "5": [("04_business_travel_policy", "2")],
    "6": [("05_expense_reimbursement_policy", "2")],
    "7": [("06_it_equipment_and_security_policy", "2")],
    "8": [("07_learning_and_development_policy", "1"), ("07_learning_and_development_policy", "2")],
    "9": [("08_parental_leave_policy", "2")],
    "10": [("09_code_of_conduct_gifts_policy", "2")],
    "11": [
        ("04_business_travel_policy", "1"),
        ("04_business_travel_policy", "4"),
        ("05_expense_reimbursement_policy", "3"),
    ],
    "12": [("07_learning_and_development_policy", "4"), ("01_annual_leave_policy", "6")],
}


def _questions() -> list[EvaluationQuestion]:
    return load_questions(QUESTIONS_PATH)


def _valid_pending_payload(
    questions: list[EvaluationQuestion],
) -> dict[str, object]:
    results = []
    for question in questions:
        answered = int(question.id) <= 12
        results.append(
            {
                "id": question.id,
                "question": question.question,
                "http_status": 200,
                "response": {
                    "question": question.question,
                    "answered": answered,
                    "answer": (
                        "A mocked answer."
                        if answered
                        else "The policy documents do not contain information about this."
                    ),
                    "citations": (
                        [
                            {
                                "doc_id": "sample_policy",
                                "section": "1",
                                "quote": "A complete source sentence.",
                            }
                        ]
                        if answered
                        else []
                    ),
                },
            }
        )
    return {"results": results}


def _write_pending(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def _all_grades(
    questions: list[EvaluationQuestion],
    outcomes: tuple[str, ...] | None = None,
) -> list[HumanGrade]:
    selected_outcomes = outcomes or tuple("correct" for _ in questions)
    grades = []
    for index, question in enumerate(questions):
        outcome = selected_outcomes[index % len(selected_outcomes)]
        notes = "Reviewer note." if outcome not in {"correct", "correct_refusal"} else ""
        grades.append(
            HumanGrade(
                id=question.id,
                question=question.question,
                answered=index < 12,
                answer=f"Answer {question.id}",
                citations=(
                    (
                        ("policy_one", "2", "First exact source quote."),
                        ("policy_two", "4", "Second exact source quote."),
                    )
                    if question.id == "1"
                    else (("policy_one", "2", "An exact source quote."),)
                    if index < 12
                    else ()
                ),
                outcome=outcome,
                notes=notes,
            )
        )
    return grades


def test_all_fifteen_exact_questions_load_in_order() -> None:
    questions = _questions()

    assert [question.question for question in questions] == EXPECTED_QUESTIONS
    assert [question.id for question in questions] == [str(i) for i in range(1, 16)]


def test_question_csv_header_is_exact() -> None:
    with QUESTIONS_PATH.open("r", encoding="utf-8-sig", newline="") as question_file:
        assert next(csv.reader(question_file)) == ["id", "question"]


def test_question_ids_one_through_fifteen_are_present_exactly_once() -> None:
    ids = [question.id for question in _questions()]

    assert len(ids) == 15
    assert len(set(ids)) == 15
    assert set(ids) == {str(number) for number in range(1, 16)}


def test_rubric_covers_every_question() -> None:
    rubric = load_rubric(RUBRIC_PATH)

    assert set(rubric) == {str(number) for number in range(1, 16)}
    assert all(
        {"expected_action", "expected_facts", "expected_sources", "important_qualifications"}
        <= set(entry)
        for entry in rubric.values()
    )


def test_unsupported_questions_are_marked_refuse_without_sources() -> None:
    rubric = load_rubric(RUBRIC_PATH)

    for question_id in ("13", "14", "15"):
        assert rubric[question_id]["expected_action"] == "refuse"
        assert rubric[question_id]["expected_sources"] == []


def test_supported_questions_have_expected_source_sections() -> None:
    rubric = load_rubric(RUBRIC_PATH)

    for question_id, expected in EXPECTED_SOURCES.items():
        sources = rubric[question_id]["expected_sources"]
        actual = [(source["doc_id"], source["section"]) for source in sources]
        assert actual == expected


def test_fetch_posts_all_exact_questions_and_saves_responses(tmp_path: Path) -> None:
    seen: list[tuple[str, str, dict[str, object]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append((request.method, request.url.path, body))
        return httpx.Response(
            200,
            json={
                "question": body["question"],
                "answered": False,
                "answer": "The policy documents do not contain information about this.",
                "citations": [],
            },
        )

    output_path = tmp_path / "pending_results.json"
    messages: list[str] = []
    pending = fetch_and_save(
        "http://policy.test",
        output_path=output_path,
        transport=httpx.MockTransport(handler),
        output_fn=messages.append,
    )

    assert len(seen) == 15
    assert all(method == "POST" and path == "/ask" for method, path, _ in seen)
    assert [body for _, _, body in seen] == [
        {"question": question} for question in EXPECTED_QUESTIONS
    ]
    assert len(pending["results"]) == 15
    assert json.loads(output_path.read_text(encoding="utf-8")) == pending
    assert "Fetched 15 questions" in messages[0]
    assert DEFAULT_TIMEOUT_SECONDS < 60


def test_http_and_request_errors_are_captured_without_secret_details(
    tmp_path: Path,
) -> None:
    questions = _questions()
    messages: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if body["question"] == questions[0].question:
            return httpx.Response(503, json={"error": "Service unavailable."})
        if body["question"] == questions[1].question:
            raise httpx.ConnectError("secret-token-value", request=request)
        return httpx.Response(200, json={"question": body["question"]})

    output_path = tmp_path / "pending.json"
    pending = fetch_and_save(
        "http://policy.test",
        output_path=output_path,
        transport=httpx.MockTransport(handler),
        output_fn=messages.append,
    )
    records = pending["results"]

    assert records[0]["http_status"] == 503
    assert records[0]["response"] == {"error": "Service unavailable."}
    assert records[1]["http_status"] is None
    assert records[1]["request_error"]["type"] == "ConnectError"
    assert records[1]["request_error"]["message"] == (
        "HTTP request failed; check API availability and URL."
    )
    assert "secret-token-value" not in output_path.read_text(encoding="utf-8")
    assert "secret-token-value" not in "\n".join(messages)
    assert "HTTP error question IDs: 1." in "\n".join(messages)
    assert "Request error question IDs: 2." in "\n".join(messages)


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"results": []},
        {"results": [{"id": "1", "question": EXPECTED_QUESTIONS[0], "http_status": 200, "response": {}}]},
        {"results": [{"id": "1", "question": EXPECTED_QUESTIONS[0], "http_status": "200", "response": {}}]},
    ],
    ids=["missing-results", "empty", "missing-question-rows", "malformed-status"],
)
def test_missing_or_malformed_pending_data_is_rejected(
    tmp_path: Path,
    payload: object,
) -> None:
    path = tmp_path / "pending.json"
    _write_pending(path, payload)

    with pytest.raises(EvaluationError):
        load_pending_results(path, _questions())


def test_malformed_pending_json_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "pending.json"
    path.write_text("{bad json", encoding="utf-8")

    with pytest.raises(EvaluationError, match="malformed JSON"):
        load_pending_results(path, _questions())


def test_human_outcomes_are_restricted_to_six_permitted_labels() -> None:
    notes_required = {
        "partially_correct",
        "incorrect",
        "wrong_refusal",
        "missed_refusal",
    }
    for outcome in OUTCOMES:
        validate_outcome(outcome, "Reviewer explanation." if outcome in notes_required else "")

    with pytest.raises(ValueError, match="Outcome must be one of"):
        validate_outcome("automatic_pass", "")


@pytest.mark.parametrize(
    "outcome",
    ["partially_correct", "incorrect", "wrong_refusal", "missed_refusal"],
)
def test_notes_are_required_for_non_correct_outcomes(outcome: str) -> None:
    with pytest.raises(ValueError, match="Notes are required"):
        validate_outcome(outcome, " \t ")
    validate_outcome(outcome, "Reviewer explanation.")


@pytest.mark.parametrize("outcome", ["correct", "correct_refusal"])
def test_notes_may_be_empty_for_correct_outcomes(outcome: str) -> None:
    validate_outcome(outcome, "")


def test_human_grading_displays_reference_and_actual_data_and_records_choices(
    tmp_path: Path,
) -> None:
    questions = _questions()
    pending_path = tmp_path / "pending.json"
    _write_pending(pending_path, _valid_pending_payload(questions))
    records = load_pending_results(pending_path, questions)
    rubric = load_rubric(RUBRIC_PATH)
    choices: Iterator[str] = iter(
        value
        for index in range(15)
        for value in (("correct_refusal" if index >= 12 else "correct"), "")
    )
    displayed: list[str] = []

    grades = collect_human_grades(
        questions,
        records,
        rubric,
        input_fn=lambda _prompt: next(choices),
        output_fn=displayed.append,
    )

    assert len(grades) == 15
    assert [grade.outcome for grade in grades[12:]] == ["correct_refusal"] * 3
    assert any("Expected facts:" in line for line in displayed)
    assert any("Important qualifications:" in line for line in displayed)
    assert any("Actual answered:" in line for line in displayed)
    assert any("Actual citations:" in line for line in displayed)
    assert any("HTTP status: 200" in line for line in displayed)
    assert any("missed_refusal:" in line for line in displayed)
    assert any("A complete source sentence." in line for line in displayed)
    assert grades[0].citations == (
        ("sample_policy", "1", "A complete source sentence."),
    )


@pytest.mark.parametrize(
    "invalid_case",
    [
        "non-boolean-answered",
        "non-string-answer",
        "non-list-citations",
        "answered-without-citations",
        "refused-with-citations",
        "incorrect-refusal-text",
        "missing-quote",
        "blank-quote",
        "empty-doc-id",
        "empty-section",
    ],
)
def test_malformed_api_answer_or_citation_is_rejected_before_grading(
    tmp_path: Path,
    invalid_case: str,
) -> None:
    questions = _questions()
    payload = _valid_pending_payload(questions)
    response = payload["results"][0]["response"]
    valid_citation = {
        "doc_id": "sample_policy",
        "section": "1",
        "quote": "A complete source sentence.",
    }

    if invalid_case == "non-boolean-answered":
        response["answered"] = "true"
    elif invalid_case == "non-string-answer":
        response["answer"] = 42
    elif invalid_case == "non-list-citations":
        response["citations"] = {"doc_id": "sample_policy"}
    elif invalid_case == "answered-without-citations":
        response["citations"] = []
    elif invalid_case == "refused-with-citations":
        response["answered"] = False
        response["answer"] = (
            "The policy documents do not contain information about this."
        )
        response["citations"] = [valid_citation]
    elif invalid_case == "incorrect-refusal-text":
        response["answered"] = False
        response["answer"] = "I cannot answer that."
        response["citations"] = []
    elif invalid_case == "missing-quote":
        response["citations"] = [{"doc_id": "sample_policy", "section": "1"}]
    elif invalid_case == "blank-quote":
        response["citations"] = [{**valid_citation, "quote": " \n "}]
    elif invalid_case == "empty-doc-id":
        response["citations"] = [{**valid_citation, "doc_id": " "}]
    else:
        response["citations"] = [{**valid_citation, "section": ""}]

    pending_path = tmp_path / "pending.json"
    _write_pending(pending_path, payload)
    records = load_pending_results(pending_path, questions)
    grading_prompts: list[str] = []

    with pytest.raises(EvaluationError):
        collect_human_grades(
            questions,
            records,
            load_rubric(RUBRIC_PATH),
            input_fn=lambda prompt: grading_prompts.append(prompt) or "correct",
            output_fn=lambda _message: None,
        )

    assert grading_prompts == []


@pytest.mark.parametrize("answer", ["", " \t\n "], ids=["empty", "whitespace-only"])
def test_empty_or_whitespace_api_answer_is_rejected_before_grading(
    tmp_path: Path,
    answer: str,
) -> None:
    questions = _questions()
    payload = _valid_pending_payload(questions)
    payload["results"][0]["response"]["answer"] = answer
    pending_path = tmp_path / "pending.json"
    _write_pending(pending_path, payload)
    records = load_pending_results(pending_path, questions)
    grading_prompts: list[str] = []

    with pytest.raises(EvaluationError, match="has an empty answer"):
        collect_human_grades(
            questions,
            records,
            load_rubric(RUBRIC_PATH),
            input_fn=lambda prompt: grading_prompts.append(prompt) or "correct",
            output_fn=lambda _message: None,
        )

    assert grading_prompts == []


def test_nonempty_api_answer_is_preserved_without_modification(
    tmp_path: Path,
) -> None:
    questions = _questions()
    payload = _valid_pending_payload(questions)
    original_answer = "  Answer with preserved whitespace.  "
    payload["results"][0]["response"]["answer"] = original_answer
    pending_path = tmp_path / "pending.json"
    _write_pending(pending_path, payload)
    records = load_pending_results(pending_path, questions)
    choices: Iterator[str] = iter(
        value
        for index in range(15)
        for value in (("correct_refusal" if index >= 12 else "correct"), "")
    )

    grades = collect_human_grades(
        questions,
        records,
        load_rubric(RUBRIC_PATH),
        input_fn=lambda _prompt: next(choices),
        output_fn=lambda _message: None,
    )

    assert grades[0].answer == original_answer


def test_results_csv_has_exact_columns_and_fifteen_rows(tmp_path: Path) -> None:
    questions = _questions()
    output_path = tmp_path / "results.csv"

    write_results_csv(_all_grades(questions), questions, output_path)

    with output_path.open("r", encoding="utf-8", newline="") as result_file:
        reader = csv.DictReader(result_file)
        rows = list(reader)
        assert reader.fieldnames == list(RESULT_COLUMNS)
    assert len(rows) == 15
    assert [row["id"] for row in rows] == [str(number) for number in range(1, 16)]
    assert {row["answered"] for row in rows} <= {"true", "false"}
    assert rows[0]["question"] == EXPECTED_QUESTIONS[0]
    assert rows[0]["answer"] == "Answer 1"


def test_csv_citations_are_joined_with_semicolons(tmp_path: Path) -> None:
    questions = _questions()
    output_path = tmp_path / "results.csv"

    write_results_csv(_all_grades(questions), questions, output_path)

    with output_path.open("r", encoding="utf-8", newline="") as result_file:
        first_row = next(csv.DictReader(result_file))
    assert first_row["citations"] == "policy_one#2;policy_two#4"
    assert "quote" not in first_row


def test_results_have_exactly_one_row_per_question_id(tmp_path: Path) -> None:
    questions = _questions()
    output_path = tmp_path / "results.csv"
    write_results_csv(_all_grades(questions), questions, output_path)

    with output_path.open("r", encoding="utf-8", newline="") as result_file:
        ids = [row["id"] for row in csv.DictReader(result_file)]

    assert len(ids) == 15
    assert len(set(ids)) == 15


def test_outcome_summary_counts_correct_refusals_and_failures() -> None:
    questions = _questions()
    outcomes = (
        "correct",
        "correct_refusal",
        "partially_correct",
        "incorrect",
        "wrong_refusal",
        "missed_refusal",
    )

    summary = summarize_outcomes(_all_grades(questions, outcomes))

    assert summary == {
        "correct_answers": 3,
        "correct_refusals": 3,
        "failures": 9,
        "outcome_counts": {
            "correct": 3,
            "partially_correct": 3,
            "incorrect": 2,
            "correct_refusal": 3,
            "wrong_refusal": 2,
            "missed_refusal": 2,
        },
    }


def test_incomplete_grading_cannot_create_final_csv(tmp_path: Path) -> None:
    questions = _questions()
    output_path = tmp_path / "results.csv"

    with pytest.raises(EvaluationError, match="all 15 questions are graded"):
        write_results_csv(_all_grades(questions)[:-1], questions, output_path)

    assert not output_path.exists()


def test_unanswered_fetch_results_cannot_be_human_graded(tmp_path: Path) -> None:
    questions = _questions()
    payload = _valid_pending_payload(questions)
    payload["results"][0]["http_status"] = None
    payload["results"][0]["response"] = None
    payload["results"][0]["request_error"] = {
        "type": "ConnectError",
        "message": "HTTP request failed.",
    }
    path = tmp_path / "pending.json"
    _write_pending(path, payload)

    with pytest.raises(EvaluationError, match="rerun fetch"):
        records = load_pending_results(path, questions)
        collect_human_grades(
            questions,
            records,
            load_rubric(RUBRIC_PATH),
            input_fn=lambda _prompt: "correct",
            output_fn=lambda _message: None,
        )
