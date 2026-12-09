"""Fetch policy API responses and collect human-graded evaluation results."""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Sequence

import httpx

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_QUESTIONS_PATH = PROJECT_ROOT / "evaluation" / "test_questions.csv"
DEFAULT_RUBRIC_PATH = PROJECT_ROOT / "evaluation" / "reference_rubric.json"
DEFAULT_PENDING_PATH = PROJECT_ROOT / "evaluation" / "pending_results.json"
DEFAULT_RESULTS_PATH = PROJECT_ROOT / "evaluation" / "results.csv"
DEFAULT_TIMEOUT_SECONDS = 55.0
STANDARD_REFUSAL = "The policy documents do not contain information about this."
QUESTION_IDS = tuple(str(number) for number in range(1, 16))
RESULT_COLUMNS = (
    "id",
    "question",
    "answered",
    "answer",
    "citations",
    "outcome",
    "notes",
)
OUTCOMES = (
    "correct",
    "partially_correct",
    "incorrect",
    "correct_refusal",
    "wrong_refusal",
    "missed_refusal",
)
OUTCOME_DEFINITIONS = {
    "correct": "All necessary facts and qualifications are accurate and cited.",
    "partially_correct": "Some relevant information is correct, but important facts or qualifications are missing.",
    "incorrect": "The answer is wrong or inadequately supported when policy information exists.",
    "correct_refusal": "The system correctly refuses a question not answered by the policies.",
    "wrong_refusal": "The system refuses even though the supplied policies contain the answer.",
    "missed_refusal": "The system answers a question the supplied policies do not cover.",
}
NOTES_REQUIRED_OUTCOMES = frozenset(
    {"partially_correct", "incorrect", "wrong_refusal", "missed_refusal"}
)


class EvaluationError(Exception):
    """Raised when evaluation input or grading data is incomplete or invalid."""


@dataclass(frozen=True)
class EvaluationQuestion:
    """One exact question from the supplied evaluation CSV."""

    id: str
    question: str


@dataclass(frozen=True)
class HumanGrade:
    """A human-selected outcome and the observed API response for one question."""

    id: str
    question: str
    answered: bool
    answer: str
    citations: tuple[tuple[str, str, str], ...]
    outcome: str
    notes: str


def load_questions(path: str | Path = DEFAULT_QUESTIONS_PATH) -> list[EvaluationQuestion]:
    """Load and validate the exact 15 question rows."""
    try:
        with Path(path).open("r", encoding="utf-8-sig", newline="") as question_file:
            reader = csv.DictReader(question_file)
            if reader.fieldnames != ["id", "question"]:
                raise EvaluationError(
                    "Question CSV must contain exactly the id and question columns."
                )
            rows = list(reader)
    except (OSError, UnicodeError) as error:
        raise EvaluationError(f"Unable to read question CSV: {error}") from error
    except csv.Error as error:
        raise EvaluationError("Question CSV is malformed.") from error

    questions: list[EvaluationQuestion] = []
    seen_ids: set[str] = set()
    for row in rows:
        question_id = row.get("id")
        question_text = row.get("question")
        if not isinstance(question_id, str) or not isinstance(question_text, str):
            raise EvaluationError("Question CSV contains a malformed row.")
        if question_id in seen_ids:
            raise EvaluationError(f"Question CSV contains duplicate ID {question_id}.")
        if not question_text.strip():
            raise EvaluationError(f"Question {question_id} is empty.")
        seen_ids.add(question_id)
        questions.append(EvaluationQuestion(question_id, question_text))

    if seen_ids != set(QUESTION_IDS) or len(questions) != len(QUESTION_IDS):
        raise EvaluationError("Question CSV must contain IDs 1 through 15 exactly once.")
    return sorted(questions, key=lambda question: int(question.id))


def load_rubric(
    path: str | Path = DEFAULT_RUBRIC_PATH,
) -> dict[str, dict[str, object]]:
    """Load the human-review rubric and validate coverage and required fields."""
    try:
        rubric_data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError) as error:
        raise EvaluationError(f"Unable to read reference rubric: {error}") from error
    except json.JSONDecodeError as error:
        raise EvaluationError("Reference rubric is malformed JSON.") from error

    if not isinstance(rubric_data, list):
        raise EvaluationError("Reference rubric must be a JSON array.")

    rubric: dict[str, dict[str, object]] = {}
    for entry in rubric_data:
        if not isinstance(entry, dict):
            raise EvaluationError("Reference rubric contains a malformed entry.")
        question_id = entry.get("id")
        if not isinstance(question_id, str) or question_id in rubric:
            raise EvaluationError("Reference rubric IDs must be unique strings.")
        if entry.get("expected_action") not in {"answer", "refuse"}:
            raise EvaluationError(f"Rubric question {question_id} has an invalid action.")
        if not isinstance(entry.get("expected_facts"), list):
            raise EvaluationError(f"Rubric question {question_id} has invalid facts.")
        if not isinstance(entry.get("expected_sources"), list):
            raise EvaluationError(f"Rubric question {question_id} has invalid sources.")
        if not isinstance(entry.get("important_qualifications"), list):
            raise EvaluationError(
                f"Rubric question {question_id} has invalid qualifications."
            )
        rubric[question_id] = entry

    if set(rubric) != set(QUESTION_IDS) or len(rubric) != len(QUESTION_IDS):
        raise EvaluationError("Reference rubric must cover IDs 1 through 15 exactly once.")
    return rubric


def fetch_questions(
    questions: Sequence[EvaluationQuestion],
    client: httpx.Client,
) -> list[dict[str, object]]:
    """POST every question and capture status, JSON body, or a safe request error."""
    records: list[dict[str, object]] = []
    for question in questions:
        try:
            response = client.post("/ask", json={"question": question.question})
        except httpx.RequestError as error:
            records.append(
                {
                    "id": question.id,
                    "question": question.question,
                    "http_status": None,
                    "response": None,
                    "request_error": {
                        "type": type(error).__name__,
                        "message": "HTTP request failed; check API availability and URL.",
                    },
                }
            )
            continue

        try:
            response_body = response.json()
            response_error = None
        except ValueError:
            response_body = None
            response_error = "API response was not valid JSON."

        record: dict[str, object] = {
            "id": question.id,
            "question": question.question,
            "http_status": response.status_code,
            "response": response_body,
        }
        if response_error is not None:
            record["response_error"] = response_error
        records.append(record)
    return records


def fetch_and_save(
    base_url: str,
    *,
    questions_path: str | Path = DEFAULT_QUESTIONS_PATH,
    output_path: str | Path = DEFAULT_PENDING_PATH,
    transport: httpx.BaseTransport | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    output_fn: Callable[[str], None] = print,
) -> dict[str, object]:
    """Fetch all questions, persist pending responses, and report safe summaries."""
    if timeout <= 0 or timeout >= 60:
        raise ValueError("timeout must be greater than zero and below 60 seconds.")
    questions = load_questions(questions_path)
    try:
        with httpx.Client(
            base_url=base_url.rstrip("/") + "/",
            timeout=timeout,
            transport=transport,
        ) as client:
            records = fetch_questions(questions, client)
    except httpx.InvalidURL as error:
        raise EvaluationError("The API base URL is invalid.") from error

    pending: dict[str, object] = {"results": records}
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(pending, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    http_error_ids = [
        str(record["id"])
        for record in records
        if isinstance(record.get("http_status"), int)
        and not 200 <= int(record["http_status"]) < 300
    ]
    request_error_ids = [
        str(record["id"]) for record in records if "request_error" in record
    ]
    response_error_ids = [
        str(record["id"]) for record in records if "response_error" in record
    ]
    output_fn(
        f"Fetched {len(records)} questions. HTTP errors: {len(http_error_ids)}; "
        f"request errors: {len(request_error_ids)}; invalid JSON responses: "
        f"{len(response_error_ids)}. Captured data saved to {destination}."
    )
    if http_error_ids:
        output_fn(f"HTTP error question IDs: {', '.join(http_error_ids)}.")
    if request_error_ids:
        output_fn(f"Request error question IDs: {', '.join(request_error_ids)}.")
    if response_error_ids:
        output_fn(f"Invalid JSON question IDs: {', '.join(response_error_ids)}.")
    return pending


def load_pending_results(
    path: str | Path,
    questions: Sequence[EvaluationQuestion],
) -> dict[str, dict[str, object]]:
    """Read pending fetch output and require exactly one record per question."""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError) as error:
        raise EvaluationError(f"Unable to read pending results: {error}") from error
    except json.JSONDecodeError as error:
        raise EvaluationError("Pending results are malformed JSON.") from error

    if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
        raise EvaluationError("Pending results must contain a results array.")

    expected_questions = {question.id: question.question for question in questions}
    records: dict[str, dict[str, object]] = {}
    for record in payload["results"]:
        if not isinstance(record, dict):
            raise EvaluationError("Pending results contain a malformed record.")
        record_id = record.get("id")
        if not isinstance(record_id, str) or record_id not in expected_questions:
            raise EvaluationError("Pending results contain an unknown question ID.")
        if record_id in records:
            raise EvaluationError(f"Pending results contain duplicate ID {record_id}.")
        if record.get("question") != expected_questions[record_id]:
            raise EvaluationError(f"Pending question {record_id} does not match the CSV.")
        status = record.get("http_status")
        if status is not None and (
            isinstance(status, bool) or not isinstance(status, int) or not 100 <= status <= 599
        ):
            raise EvaluationError(f"Pending question {record_id} has an invalid HTTP status.")
        if "response" not in record:
            raise EvaluationError(f"Pending question {record_id} is missing its response.")
        records[record_id] = record

    if set(records) != set(expected_questions):
        raise EvaluationError("Pending results must contain all 15 question IDs exactly once.")
    return records


def _validated_api_response(
    question: EvaluationQuestion,
    record: Mapping[str, object],
) -> tuple[bool, str, tuple[tuple[str, str, str], ...]]:
    """Require a successful, correctly shaped API response before grading."""
    status = record.get("http_status")
    if not isinstance(status, int) or isinstance(status, bool) or not 200 <= status < 300:
        raise EvaluationError(
            f"Question {question.id} has no successful API response; rerun fetch."
        )
    response = record.get("response")
    if not isinstance(response, dict):
        raise EvaluationError(f"Question {question.id} has no JSON API response.")
    if response.get("question") != question.question:
        raise EvaluationError(f"API response question {question.id} does not match.")
    answered = response.get("answered")
    answer = response.get("answer")
    raw_citations = response.get("citations")
    if not isinstance(answered, bool) or not isinstance(answer, str):
        raise EvaluationError(f"API response {question.id} is missing answer fields.")
    if not answer.strip():
        raise EvaluationError(f"API response {question.id} has an empty answer.")
    if not isinstance(raw_citations, list):
        raise EvaluationError(f"API response {question.id} has malformed citations.")
    if answered and not raw_citations:
        raise EvaluationError(
            f"Answered API response {question.id} must include at least one citation."
        )
    if not answered and raw_citations:
        raise EvaluationError(
            f"Refused API response {question.id} must not include citations."
        )
    if not answered and answer != STANDARD_REFUSAL:
        raise EvaluationError(
            f"Refused API response {question.id} has an invalid refusal message."
        )

    citations: list[tuple[str, str, str]] = []
    for citation in raw_citations:
        if not isinstance(citation, dict):
            raise EvaluationError(f"API response {question.id} has malformed citations.")
        doc_id = citation.get("doc_id")
        section = citation.get("section")
        quote = citation.get("quote")
        if (
            not isinstance(doc_id, str)
            or not doc_id.strip()
            or not isinstance(section, str)
            or not section.strip()
            or not isinstance(quote, str)
            or not quote.strip()
        ):
            raise EvaluationError(f"API response {question.id} has malformed citations.")
        citations.append((doc_id, section, quote))
    return answered, answer, tuple(citations)


def validate_outcome(outcome: str, notes: str) -> None:
    """Validate a human-selected label and required explanatory notes."""
    if outcome not in OUTCOMES:
        raise ValueError(f"Outcome must be one of: {', '.join(OUTCOMES)}.")
    if outcome in NOTES_REQUIRED_OUTCOMES and not notes.strip():
        raise ValueError(f"Notes are required for outcome '{outcome}'.")


def collect_human_grades(
    questions: Sequence[EvaluationQuestion],
    pending_records: Mapping[str, Mapping[str, object]],
    rubric: Mapping[str, Mapping[str, object]],
    *,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> list[HumanGrade]:
    """Display actual/reference data and require a human outcome for every item."""
    observed: dict[str, tuple[bool, str, tuple[tuple[str, str, str], ...]]] = {}
    for question in questions:
        if question.id not in pending_records:
            raise EvaluationError(f"Missing pending result for question {question.id}.")
        observed[question.id] = _validated_api_response(
            question,
            pending_records[question.id],
        )
        if question.id not in rubric:
            raise EvaluationError(f"Missing rubric entry for question {question.id}.")

    grades: list[HumanGrade] = []
    output_fn("Outcome definitions:")
    for outcome in OUTCOMES:
        output_fn(f"  {outcome}: {OUTCOME_DEFINITIONS[outcome]}")
    for question in questions:
        answered, answer, citations = observed[question.id]
        reference = rubric[question.id]
        output_fn(f"\nQuestion {question.id}: {question.question}")
        output_fn(f"Expected action: {reference['expected_action']}")
        output_fn(
            "Expected facts: "
            + json.dumps(reference["expected_facts"], ensure_ascii=False)
        )
        output_fn(
            "Important qualifications: "
            + json.dumps(reference["important_qualifications"], ensure_ascii=False)
        )
        output_fn(
            "Expected sources: "
            + json.dumps(reference["expected_sources"], ensure_ascii=False)
        )
        output_fn(f"Actual answered: {str(answered).lower()}")
        output_fn(f"Actual answer: {answer}")
        output_fn(
            "Actual citations: "
            + json.dumps(
                [
                    {"doc_id": doc_id, "section": section, "quote": quote}
                    for doc_id, section, quote in citations
                ],
                ensure_ascii=False,
            )
        )
        output_fn(f"HTTP status: {pending_records[question.id]['http_status']}")

        while True:
            outcome = input_fn(f"Outcome ({', '.join(OUTCOMES)}): ").strip()
            if outcome not in OUTCOMES:
                output_fn(f"Choose exactly one of: {', '.join(OUTCOMES)}.")
                continue
            notes = input_fn("Notes (required for non-correct outcomes): ")
            try:
                validate_outcome(outcome, notes)
            except ValueError as error:
                output_fn(str(error))
                continue
            break
        grades.append(
            HumanGrade(
                id=question.id,
                question=question.question,
                answered=answered,
                answer=answer,
                citations=citations,
                outcome=outcome,
                notes=notes,
            )
        )
    return grades


def _validate_complete_grades(
    grades: Sequence[HumanGrade],
    questions: Sequence[EvaluationQuestion],
) -> None:
    expected = {question.id: question.question for question in questions}
    seen: set[str] = set()
    for grade in grades:
        if grade.id not in expected or grade.id in seen:
            raise EvaluationError("Grades contain an unknown or duplicate question ID.")
        if grade.question != expected[grade.id]:
            raise EvaluationError(f"Grade question {grade.id} does not match the CSV.")
        if not isinstance(grade.answered, bool):
            raise EvaluationError(f"Grade {grade.id} has an invalid answered value.")
        validate_outcome(grade.outcome, grade.notes)
        seen.add(grade.id)
    if seen != set(expected) or len(grades) != len(expected):
        raise EvaluationError("Cannot write results until all 15 questions are graded.")


def write_results_csv(
    grades: Sequence[HumanGrade],
    questions: Sequence[EvaluationQuestion],
    path: str | Path = DEFAULT_RESULTS_PATH,
) -> None:
    """Write the final seven-column CSV only after all human grades are complete."""
    _validate_complete_grades(grades, questions)
    grades_by_id = {grade.id: grade for grade in grades}
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=RESULT_COLUMNS, lineterminator="\n")
    writer.writeheader()
    for question in questions:
        grade = grades_by_id[question.id]
        writer.writerow(
            {
                "id": grade.id,
                "question": grade.question,
                "answered": str(grade.answered).lower(),
                "answer": grade.answer,
                "citations": ";".join(
                    f"{doc_id}#{section}"
                    for doc_id, section, _quote in grade.citations
                ),
                "outcome": grade.outcome,
                "notes": grade.notes,
            }
        )
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(output.getvalue(), encoding="utf-8", newline="")


def summarize_outcomes(grades: Sequence[HumanGrade]) -> dict[str, object]:
    """Calculate human outcome counts without inferring any grade."""
    counts = Counter(grade.outcome for grade in grades)
    outcome_counts = {outcome: counts.get(outcome, 0) for outcome in OUTCOMES}
    return {
        "correct_answers": outcome_counts["correct"],
        "correct_refusals": outcome_counts["correct_refusal"],
        "failures": len(grades)
        - outcome_counts["correct"]
        - outcome_counts["correct_refusal"],
        "outcome_counts": outcome_counts,
    }


def _print_summary(grades: Sequence[HumanGrade], output_fn: Callable[[str], None]) -> None:
    summary = summarize_outcomes(grades)
    output_fn(f"Correct answers: {summary['correct_answers']}")
    output_fn(f"Correct refusals: {summary['correct_refusals']}")
    output_fn(f"Failures: {summary['failures']}")
    output_fn("Individual outcome counts:")
    for outcome, count in summary["outcome_counts"].items():
        output_fn(f"  {outcome}: {count}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    fetch_parser = commands.add_parser("fetch", help="Fetch API responses for all questions.")
    fetch_parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    fetch_parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS_PATH)
    fetch_parser.add_argument("--output", type=Path, default=DEFAULT_PENDING_PATH)
    fetch_parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_SECONDS)

    grade_parser = commands.add_parser("grade", help="Collect human grades and write CSV.")
    grade_parser.add_argument("--input", type=Path, default=DEFAULT_PENDING_PATH)
    grade_parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS_PATH)
    grade_parser.add_argument("--rubric", type=Path, default=DEFAULT_RUBRIC_PATH)
    grade_parser.add_argument("--output", type=Path, default=DEFAULT_RESULTS_PATH)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run one CLI stage; errors are concise and do not expose response details."""
    args = _build_parser().parse_args(argv)
    try:
        if args.command == "fetch":
            fetch_and_save(
                args.base_url,
                questions_path=args.questions,
                output_path=args.output,
                timeout=args.timeout,
            )
            return 0

        questions = load_questions(args.questions)
        rubric = load_rubric(args.rubric)
        pending_records = load_pending_results(args.input, questions)
        grades = collect_human_grades(questions, pending_records, rubric)
        write_results_csv(grades, questions, args.output)
        _print_summary(grades, print)
        print(f"Human-reviewed results saved to {args.output}.")
        return 0
    except (EvaluationError, OSError, ValueError, httpx.HTTPError) as error:
        print(f"Evaluation failed: {error}", file=sys.stderr)
        return 1
    except (EOFError, KeyboardInterrupt):
        print("Evaluation stopped; no final results CSV was written.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
