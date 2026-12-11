# Project Report

## Executive summary

The Company Policy Q&A Assistant is a local evidence-based RAG API over ten
supplied Markdown policies. The default answer path uses Sentence Transformers
MiniLM embeddings, ChromaDB retrieval, deterministic topic/evidence selection,
and exact source excerpts. Gemini remains only as legacy code and is not used
by the default API factory.

## Problem and objectives

The service must answer employee policy questions from the supplied corpus,
cite exact source text, refuse unsupported questions, and expose a validated
FastAPI contract. It must not use external model credentials or general
knowledge for answers.

## Architecture

The API loads policies lazily, parses numbered headings, chunks section text,
embeds chunks, retrieves top-k candidates, applies policy-topic constraints,
and returns exact excerpts or a standard refusal.

## Data ingestion and retrieval

Ingestion discovers Markdown files in filename order and recognizes
`## <number>. <title>` headings. Section text is preserved as exact source
substrings. The retriever uses
`sentence-transformers/all-MiniLM-L6-v2`, an ephemeral ChromaDB cosine
collection, and a default top-k of five.

## Citation and refusal design

Successful citations contain `doc_id`, `section`, and an exact quote from the
retrieved policy chunk. Unsupported or mixed questions with unsupported parts
use exactly:

`The policy documents do not contain information about this.`

## API implementation

`GET /health` returns `{"status":"ok"}`. `POST /ask` preserves the original
question and validates one non-blank string with a maximum of 1,000 characters.
The custom validation response is a safe JSON `error` object.

## Testing

Automated tests cover ingestion, MiniLM/Chroma interfaces, local answer
selection, exact citations, compound questions, refusal behavior, API validation,
safe errors, and evaluation workflows. Test counts must be reported from the
latest completed run only.

Latest verified run: 125 tests passed.

## Evaluation

The 15-question CSV and JSON rubric are complete. Human outcome grading remains
required before `evaluation/results.csv` can contain valid human labels.

## Limitations

The local extractor is lexical and heuristic; it may miss semantically valid
but differently worded evidence. It is not a generative answer engine.

## Conclusion

The core implementation is local and evidence-oriented, but submission
readiness depends on a completed live verification/evaluation run and human
grading.
