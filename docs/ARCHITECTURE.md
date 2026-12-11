# Architecture

## Request flow

```mermaid
flowchart LR
    Employee["Employee client"] --> API["FastAPI /ask"]
    API --> Schema["Pydantic AskRequest"]
    Schema --> Service["LocalEvidenceAnswerService"]
    Service --> Retriever["PolicyRetriever"]
    Retriever --> MiniLM["MiniLM embeddings"]
    Retriever --> Chroma["Ephemeral ChromaDB"]
    Chroma --> Retriever
    Retriever --> Service
    Service --> Citation["Exact source excerpts"]
    Citation --> API
    API --> Response["Answer or standard refusal"]
```

## Module roles

- `app/ingestion.py`: discovers and parses policy Markdown.
- `app/retrieval.py`: embeds chunks and performs cosine retrieval.
- `app/answering.py`: selects topic-specific evidence and exact excerpts.
- `app/schemas.py`: validates requests and response shapes.
- `app/main.py`: creates FastAPI routes and lazy service initialization.
- `evaluation/run_evaluation.py`: fetches, validates, and human-grades answers.

## Health flow

`GET /health` bypasses embedding and service initialization and returns
`{"status":"ok"}`.

## Refusal flow

When no topic-specific evidence supports every clause of the question, the
answer service returns `answered=false`, the standard refusal, and an empty
citation array.
