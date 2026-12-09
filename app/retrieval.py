"""Sentence-transformer embeddings and in-memory Chroma policy retrieval."""

from __future__ import annotations

import hashlib
import json
import math
import uuid
from dataclasses import dataclass
from typing import Protocol, Sequence

from app.ingestion import PolicyChunk

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_RETRIEVAL_COUNT = 5


class EmbeddingModel(Protocol):
    """The portion of the Sentence Transformers API used by this module."""

    def encode(self, sentences: Sequence[str], **kwargs: object) -> object:
        """Return one embedding vector per sentence."""


class PolicyRetrievalError(Exception):
    """Raised when policy embeddings or vector retrieval cannot be completed."""


@dataclass(frozen=True)
class RetrievalResult:
    """A retrieved source chunk and its ChromaDB cosine distance."""

    text: str
    doc_id: str
    section: str
    title: str
    source_file: str
    chunk_id: str
    distance: float


def _stable_chunk_ids(chunks: Sequence[PolicyChunk]) -> list[str]:
    """Build deterministic, unique IDs for a fixed ordered chunk sequence."""
    identifiers: list[str] = []
    for index, chunk in enumerate(chunks):
        source_identity = json.dumps(
            [
                chunk.doc_id,
                chunk.section,
                chunk.title,
                chunk.source_file,
                chunk.text,
                index,
            ],
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        digest = hashlib.sha256(source_identity).hexdigest()[:16]
        identifiers.append(f"chunk-{index:06d}-{digest}")
    return identifiers


def _as_vectors(encoded: object, expected_count: int) -> list[list[float]]:
    """Convert model output to validated plain-Python embedding vectors."""
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()  # type: ignore[union-attr]
    if not isinstance(encoded, (list, tuple)) or len(encoded) != expected_count:
        raise PolicyRetrievalError(
            "Embedding model returned an unexpected number or shape of vectors."
        )

    vectors: list[list[float]] = []
    expected_dimensions: int | None = None
    for row in encoded:
        if hasattr(row, "tolist"):
            row = row.tolist()  # type: ignore[union-attr]
        if not isinstance(row, (list, tuple)) or not row:
            raise PolicyRetrievalError("Embedding model returned an empty vector.")
        try:
            vector = [float(value) for value in row]
        except (TypeError, ValueError) as error:
            raise PolicyRetrievalError(
                "Embedding model returned a non-numeric vector."
            ) from error
        if not all(math.isfinite(value) for value in vector):
            raise PolicyRetrievalError(
                "Embedding model returned a non-finite vector value."
            )
        if expected_dimensions is None:
            expected_dimensions = len(vector)
        elif len(vector) != expected_dimensions:
            raise PolicyRetrievalError(
                "Embedding model returned vectors with inconsistent dimensions."
            )
        vectors.append(vector)
    return vectors


class PolicyRetriever:
    """Index policy chunks in an isolated in-memory cosine collection."""

    def __init__(
        self,
        chunks: Sequence[PolicyChunk],
        *,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        embedding_model: EmbeddingModel | None = None,
        default_retrieval_count: int = DEFAULT_RETRIEVAL_COUNT,
    ) -> None:
        """Embed and index chunks, loading the configured model on CPU if needed."""
        self._validate_count(default_retrieval_count, "default_retrieval_count")
        if not chunks:
            raise PolicyRetrievalError(
                "Cannot create a policy retriever from an empty chunk collection."
            )

        self._chunks = list(chunks)
        self.default_retrieval_count = default_retrieval_count

        if embedding_model is None:
            try:
                from sentence_transformers import SentenceTransformer

                embedding_model = SentenceTransformer(model_name, device="cpu")
            except Exception as error:
                raise PolicyRetrievalError(
                    f"Unable to load embedding model '{model_name}' on CPU: {error}"
                ) from error
        self._embedding_model = embedding_model

        try:
            import chromadb

            self._client = chromadb.EphemeralClient()
            collection_name = f"policy-{uuid.uuid4().hex}"
            self._collection = self._client.create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"},
                embedding_function=None,
            )
        except Exception as error:
            raise PolicyRetrievalError(
                f"Unable to initialize the in-memory ChromaDB collection: {error}"
            ) from error

        identifiers = _stable_chunk_ids(self._chunks)
        try:
            embeddings = self._encode([chunk.text for chunk in self._chunks])
            self._collection.add(
                ids=identifiers,
                embeddings=embeddings,
                documents=[chunk.text for chunk in self._chunks],
                metadatas=[
                    {
                        "doc_id": chunk.doc_id,
                        "section": chunk.section,
                        "title": chunk.title,
                        "source_file": chunk.source_file,
                    }
                    for chunk in self._chunks
                ],
            )
        except PolicyRetrievalError:
            raise
        except Exception as error:
            raise PolicyRetrievalError(
                f"Unable to index policy chunks in ChromaDB: {error}"
            ) from error

    @staticmethod
    def _validate_count(count: int, argument_name: str) -> None:
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError(f"{argument_name} must be a positive integer.")

    def _encode(self, texts: Sequence[str]) -> list[list[float]]:
        """Encode texts with this retriever's shared embedding model."""
        try:
            encoded = self._embedding_model.encode(
                list(texts),
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        except Exception as error:
            raise PolicyRetrievalError(f"Unable to create text embeddings: {error}") from error
        return _as_vectors(encoded, len(texts))

    def retrieve(
        self,
        question: str,
        n_results: int | None = None,
    ) -> list[RetrievalResult]:
        """Return the closest source chunks, ordered by ChromaDB cosine distance."""
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string.")

        result_count = (
            self.default_retrieval_count if n_results is None else n_results
        )
        self._validate_count(result_count, "n_results")
        result_count = min(result_count, len(self._chunks))

        try:
            query_embedding = self._encode([question.strip()])[0]
            matches = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=result_count,
                include=["documents", "metadatas", "distances"],
            )
        except PolicyRetrievalError:
            raise
        except Exception as error:
            raise PolicyRetrievalError(
                f"Unable to retrieve policy chunks from ChromaDB: {error}"
            ) from error

        documents = matches["documents"][0]
        metadatas = matches["metadatas"][0]
        identifiers = matches["ids"][0]
        distances = matches["distances"][0]
        return [
            RetrievalResult(
                text=document,
                doc_id=metadata["doc_id"],
                section=metadata["section"],
                title=metadata["title"],
                source_file=metadata["source_file"],
                chunk_id=identifier,
                distance=float(distance),
            )
            for document, metadata, identifier, distance in zip(
                documents, metadatas, identifiers, distances
            )
        ]
