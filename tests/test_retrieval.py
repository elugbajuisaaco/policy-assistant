from pathlib import Path
from typing import Sequence

import pytest

from app.ingestion import PolicyChunk, load_policy_chunks
from app.retrieval import (
    DEFAULT_RETRIEVAL_COUNT,
    PolicyRetriever,
    PolicyRetrievalError,
)

POLICIES_DIR = Path(__file__).resolve().parents[1] / "policies"


class DeterministicEmbeddingModel:
    """Small local embedding fake with stable, controllable vector values."""

    def __init__(self) -> None:
        self.vectors = {
            "query": [1.0, 0.0],
            "near": [0.9, 0.1],
            "middle": [0.5, 0.5],
            "far": [0.0, 1.0],
        }

    def encode(
        self,
        sentences: Sequence[str],
        **_kwargs: object,
    ) -> list[list[float]]:
        return [self.vectors.get(sentence, [1.0, 0.0]) for sentence in sentences]


def _chunk(
    doc_id: str,
    text: str,
    *,
    section: str = "1",
    title: str = "Test section",
    source_file: str | None = None,
) -> PolicyChunk:
    return PolicyChunk(
        doc_id=doc_id,
        section=section,
        title=title,
        text=text,
        source_file=source_file or f"{doc_id}.md",
    )


def _retriever(chunks: Sequence[PolicyChunk]) -> PolicyRetriever:
    return PolicyRetriever(chunks, embedding_model=DeterministicEmbeddingModel())


def test_all_supplied_ingestion_chunks_can_be_indexed() -> None:
    chunks = load_policy_chunks(POLICIES_DIR)

    retriever = _retriever(chunks)

    assert len(retriever.retrieve("employee policies")) == DEFAULT_RETRIEVAL_COUNT


def test_retrieval_returns_requested_number_of_results() -> None:
    chunks = [_chunk(f"doc-{index}", f"content {index}") for index in range(7)]

    results = _retriever(chunks).retrieve("query", n_results=3)

    assert len(results) == 3


def test_results_are_ranked_by_chromadb_cosine_distance() -> None:
    chunks = [
        _chunk("far-doc", "far"),
        _chunk("middle-doc", "middle"),
        _chunk("near-doc", "near"),
    ]

    results = _retriever(chunks).retrieve("query", n_results=3)

    assert [result.text for result in results] == ["near", "middle", "far"]
    assert [result.distance for result in results] == sorted(
        result.distance for result in results
    )


def test_result_retains_source_metadata_and_exact_text() -> None:
    source_chunk = _chunk(
        "04_business_travel_policy",
        "Domestic hotels: maximum NGN 80,000 per night.\n",
        section="4",
        title="Accommodation",
        source_file="04_business_travel_policy.md",
    )

    result = _retriever([source_chunk]).retrieve("query")[0]

    assert result.text == source_chunk.text
    assert result.doc_id == source_chunk.doc_id
    assert result.section == source_chunk.section
    assert result.title == source_chunk.title
    assert result.source_file == source_chunk.source_file
    assert result.distance == pytest.approx(0.0)
    assert result.chunk_id


def test_chunk_ids_are_unique_and_deterministic() -> None:
    chunks = [
        _chunk("duplicate", "same source"),
        _chunk("duplicate", "same source"),
        _chunk("other", "different source"),
    ]

    first = _retriever(chunks).retrieve("query", n_results=3)
    second = _retriever(chunks).retrieve("query", n_results=3)

    assert len({result.chunk_id for result in first}) == 3
    assert sorted(result.chunk_id for result in first) == sorted(
        result.chunk_id for result in second
    )


def test_default_retrieval_count_is_five() -> None:
    chunks = [_chunk(f"doc-{index}", f"content {index}") for index in range(8)]

    assert DEFAULT_RETRIEVAL_COUNT == 5
    assert len(_retriever(chunks).retrieve("query")) == 5


def test_custom_default_retrieval_count_is_supported() -> None:
    chunks = [_chunk(f"doc-{index}", f"content {index}") for index in range(8)]
    retriever = PolicyRetriever(
        chunks,
        embedding_model=DeterministicEmbeddingModel(),
        default_retrieval_count=2,
    )

    assert len(retriever.retrieve("query")) == 2


@pytest.mark.parametrize("question", ["", " ", "\n\t"])
def test_empty_questions_are_rejected(question: str) -> None:
    retriever = _retriever([_chunk("doc", "content")])

    with pytest.raises(ValueError, match="question must be a non-empty string"):
        retriever.retrieve(question)


@pytest.mark.parametrize("count", [0, -1, 1.5, True])
def test_invalid_retrieval_counts_are_rejected(count: object) -> None:
    retriever = _retriever([_chunk("doc", "content")])

    with pytest.raises(ValueError, match="n_results must be a positive integer"):
        retriever.retrieve("query", n_results=count)  # type: ignore[arg-type]


def test_empty_chunk_collection_produces_clear_error() -> None:
    with pytest.raises(PolicyRetrievalError, match="empty chunk collection"):
        _retriever([])


def test_retriever_handles_real_ten_document_ingestion_output() -> None:
    chunks = load_policy_chunks(POLICIES_DIR)
    retriever = _retriever(chunks)

    results = retriever.retrieve("What is the annual leave entitlement?")

    assert len(results) == DEFAULT_RETRIEVAL_COUNT
    assert all(result.text in {chunk.text for chunk in chunks} for result in results)


def test_retriever_instances_do_not_share_stale_collections() -> None:
    first = _retriever([_chunk("first-policy", "first source")])
    second = _retriever([_chunk("second-policy", "second source")])

    assert first.retrieve("query")[0].doc_id == "first-policy"
    assert second.retrieve("query")[0].doc_id == "second-policy"


def test_embedding_failures_are_reported_clearly() -> None:
    class BrokenEmbeddingModel:
        def encode(self, _sentences: Sequence[str], **_kwargs: object) -> object:
            raise RuntimeError("model unavailable")

    with pytest.raises(PolicyRetrievalError, match="Unable to create text embeddings"):
        PolicyRetriever(
            [_chunk("doc", "content")],
            embedding_model=BrokenEmbeddingModel(),
        )
