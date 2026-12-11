# Submission Checklist

| Requirement | Status | Evidence |
|---|---|---|
| Ten supplied policy documents preserved | Verified | `policies/*.md` |
| Local evidence-only answering | Verified | `app/answering.py` |
| MiniLM and ChromaDB retrieval | Verified | `app/retrieval.py` |
| Exact citations | Verified by tests | `tests/test_answering.py` |
| Standard unsupported refusal | Verified | `app/answering.py`, API tests |
| Compound claim/evidence handling | Verified live | compound regression test and live `/ask` response |
| `/health` | Implemented | `app/main.py` |
| `/ask` | Implemented | `app/main.py` |
| Input validation | Verified | API tests |
| README | Verified present | `README.md` |
| 15-question evaluation framework | Verified | `evaluation/test_questions.csv`, rubric, runner |
| Pending/live evaluation responses | Complete | `evaluation/pending_results.json` contains 15 actual HTTP 200 responses |
| Human-grading `results.csv` | Pending | `evaluation/results.csv` is an ungraded template; human grading not completed |
| Project report | Complete | `docs/PROJECT_REPORT.md` |
| Architecture document | Complete | `docs/ARCHITECTURE.md` |
| Demo guide | Complete | `docs/DEMO_GUIDE.md` |
| No commits or push | Verified | No Git commit/push performed |

## Manual tasks

1. Start the live API and allow the embedding service to initialize.
2. Run the evaluation fetch command.
3. Grade all 15 records against the reference rubric.
4. Write `evaluation/results.csv` through the grade command.
5. Review citation correctness for every successful answer.
