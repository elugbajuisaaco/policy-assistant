# Company Policy Q&A Assistant

A retrieval-augmented question-answering API for the ten fictional Markdown
company policies in `policies/`. The service retrieves policy text, returns
extractive answers with source citations, and refuses questions unsupported by
the retrieved evidence.

## Problem and objectives

Employees need a reliable way to find policy rules without receiving invented
answers or uncited guidance. This project limits its evidence corpus to the
supplied policies and returns each citation's policy document ID, section
number, and exact source text. Unsupported questions receive a fixed refusal
instead of a guess.

## Features

- FastAPI endpoints: `GET /health` and `POST /ask`.
- Lazy policy indexing on the first valid `/ask` request.
- Markdown section parsing and source-preserving text chunking.
- MiniLM embeddings and an in-memory ChromaDB cosine-similarity index.
- Deterministic, extractive answer selection with exact-text citations.
- Refusal when no sufficiently topic-specific evidence is selected or any
  explicit compound-question part is unsupported.
- Custom JSON validation errors for invalid API requests.
- Fifteen-question evaluation input, reference rubric, and an interactive
  human-grading workflow.

## Technology

- Python 3.12
- FastAPI, Pydantic, and Uvicorn
- Sentence Transformers: `sentence-transformers/all-MiniLM-L6-v2`
- Embedding dimension: 384
- ChromaDB with an ephemeral, in-memory collection
- Pytest and HTTPX for tests and evaluation requests

The MiniLM model is used for retrieval embeddings only. The active answer
generation path is **not a generative LLM** and does not call Gemini or require
a provider API key. The Gemini package and legacy service implementation remain
in the dependency/codebase, but the default API factory uses local extractive
answering.

## Architecture

On the first valid `/ask` request, the API loads the Markdown policies, parses
numbered level-two headings such as `## 3. Entitlement`, and splits each
section's original text into chunks of at most 1,000 characters. It embeds the
chunks with MiniLM and adds them to an ephemeral ChromaDB collection using
cosine distance. Each question retrieves the nearest five chunks by default.

The local answer service applies deterministic lexical/topic checks to the
retrieved chunks. When evidence passes those checks, it returns the exact
retrieved chunk text (trimmed only at its edges) as the answer and citation
quote. For a compound question it processes each recognized clause and refuses
the whole question if a clause has no selected evidence. Refusals use the
standard message below and have no citations.

This approach preserves source text but does not synthesize concise prose or
prove semantic entailment. Its lexical relevance checks can miss valid matches
or select text that a human reviewer considers insufficient for the question.
Review the returned passages and citations; do not interpret a successful
response as a human-verified answer.

## Project structure

```text
company-policy-rag/
|-- app/
|   |-- answering.py       # Local extractive answering and legacy Gemini service
|   |-- ingestion.py       # Markdown section parsing and chunking
|   |-- main.py            # FastAPI app and lazy default service factory
|   |-- retrieval.py       # MiniLM embeddings and ChromaDB retrieval
|   `-- schemas.py         # Request, response, and citation validation
|-- evaluation/
|   |-- reference_rubric.json
|   |-- run_evaluation.py
|   |-- test_questions.csv
|   |-- pending_results.json  # Created by the fetch step
|   `-- results.csv           # Created only after all human grades are entered
|-- policies/              # The ten supplied Markdown policy documents
|-- tests/
|-- .env.example
|-- .gitignore
|-- requirements.txt
`-- README.md
```

## Setup

Run these commands in PowerShell from the project root. Python 3.12 is
recommended.

```powershell
py -3.12 -m venv venv
.\venv\Scripts\python.exe -m pip install --upgrade pip
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

The embedding model must be available locally. On first use, Sentence
Transformers may download the model from Hugging Face if it is not already
cached. For an offline run, first ensure the model is cached and set
`HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` in the process environment.
No Gemini credential is needed for the default service.

## Configuration

The default API port is `8000`. When starting with `python -m app.main`, the
`PORT` environment variable can override it. The model name and retrieval
count are currently code defaults rather than API or environment settings:

- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`
- Retrieval count: 5 nearest chunks
- Maximum input question: 1,000 characters
- Maximum ingestion chunk: 1,000 characters

`.env.example` contains placeholders for the legacy Gemini configuration and
the port. The active local answer path does not read or require the Gemini
variables. Never put real credentials in source control; `.env` is excluded by
`.gitignore`.

## Start the API

From the project root:

```powershell
.\venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

The service initializes embeddings and the in-memory index lazily on the first
valid `/ask` request. `/health` does not initialize the model or index.

## API

### `GET /health`

Returns HTTP 200 when the API process is responsive:

```json
{"status":"ok"}
```

This lightweight health check does not prove that the embedding model or
policy index can initialize.

### `POST /ask`

Request:

```json
{"question":"How many days of annual leave do full-time employees receive?"}
```

A successful, evidence-supported response has the following shape:

```json
{
  "question": "How many days of annual leave do full-time employees receive?",
  "answered": true,
  "answer": "- Full-time employees receive **20 working days** of paid annual leave per calendar year after completing probation.",
  "citations": [
    {
      "doc_id": "01_annual_leave_policy",
      "section": "3",
      "quote": "- Full-time employees receive **20 working days** of paid annual leave per calendar year after completing probation."
    }
  ]
}
```

The example quote is policy source text. A response may contain a different
retrieved excerpt or multiple excerpts depending on retrieval.

Each citation contains:

- `doc_id`: policy filename without the `.md` suffix.
- `section`: numbered Markdown section as a string.
- `quote`: exact retrieved text from that policy section.

The answer uses the same source excerpts as the citations. Ingestion retains
source characters, and citation quotes are copied from retrieved chunks.

Unsupported questions receive HTTP 200 with the exact refusal and no
citations:

```json
{
  "question": "What percentage of salary does the company contribute to pension?",
  "answered": false,
  "answer": "The policy documents do not contain information about this.",
  "citations": []
}
```

### Input validation

`question` must be a non-empty, non-whitespace string of at most 1,000
characters. JSON fields other than `question` are rejected. Invalid requests
return HTTP 422 with this custom body:

```json
{
  "error": "Invalid request: question must be a non-empty string of at most 1000 characters."
}
```

## Ingestion and retrieval details

Only Markdown files under `policies/` are indexed. Ingestion recognizes
numbered level-two headings, associates each chunk with its document ID,
section, and title, and splits long section content at natural boundaries when
possible. The default maximum chunk size is 1,000 characters.

`PolicyRetriever` embeds each chunk with
`sentence-transformers/all-MiniLM-L6-v2` on CPU and stores it in a uniquely
named ChromaDB ephemeral collection configured for cosine distance. Each
question retrieves the five closest chunks by default. The collection is
in-memory and is rebuilt when a new API process initializes its service.

## Tests

Run the full automated suite from the project root:

```powershell
.\venv\Scripts\python.exe -m pytest -q
```

Tests cover policy ingestion, retrieval, answer validation, API schemas and
error handling, and evaluation input/grading behavior. Mocked tests are
regression checks; they do not substitute for checking the live model-backed
API.

Latest verified automated run: **125 tests passed**.

## Evaluation and human grading

The evaluation inputs contain 15 questions and the reference rubric covers all
15: 12 expected-answer questions and 3 expected-refusal questions. These are
reference expectations, not measured accuracy results. No response should be
marked correct automatically.

With the API running, fetch its actual responses:

```powershell
.\venv\Scripts\python.exe -m evaluation.run_evaluation fetch --base-url http://127.0.0.1:8000
```

This writes `evaluation/pending_results.json`. Review the captured answers,
citations, and rubric entries, then interactively assign a human outcome for
each question:

```powershell
.\venv\Scripts\python.exe -m evaluation.run_evaluation grade
```

The grading command writes `evaluation/results.csv` only after all 15 outcomes
are supplied. It requires notes for partial/incorrect answers and incorrect or
missed refusals. Do not treat pending responses as completed evaluation
results.

## Limitations and future work

- Lexical checks and fixed topic requirements are heuristic, not semantic
  entailment verification.
- Returning full retrieved chunks can include more information than the
  question requires.
- Compound-question splitting recognizes a limited set of explicit
  conjunctions; more complex phrasing may not be separated reliably.
- Retrieval quality depends on the local embedding model, the top-five
  selection, and policy chunk boundaries.
- The ChromaDB index is ephemeral and rebuilt per process.
- The API does not include authentication, authorization, persistence, or
  policy version selection.
- Human review is required to evaluate answer correctness and completeness.

Potential improvements include human-reviewed evaluation metrics, broader
compound-question handling, more robust evidence-to-claim validation, explicit
policy versioning, and production authentication and observability.
