"""Semantic retrieval over indexed HR and IT policy chunks."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Protocol

from rag.vector_store import PolicyVectorStore

logger = logging.getLogger("nexus.rag.retriever")

DEFAULT_TOP_K = 4
# Cosine distance threshold calibrated via retrieval experiments on
# sentence-transformers/all-MiniLM-L6-v2 (see docs/rag_evaluation.md).
DEFAULT_MAX_DISTANCE = 0.68


class QueryEmbeddingProvider(Protocol):
    """Protocol for query embedding providers (real model or deterministic fake)."""

    def embed_query(self, text: str) -> list[float]:
        """Generate an embedding vector for a user question."""


@dataclass(frozen=True)
class RetrievedChunk:
    """A retrieved policy chunk enriched with relevance and source metadata."""

    chunk_id: str
    text: str
    document_name: str
    document_type: str
    source_file: str
    page_number: int | None
    section: str
    distance: float
    similarity_score: float


@dataclass(frozen=True)
class RetrievalResult:
    """Outcome of a semantic policy retrieval call."""

    query: str
    chunks: tuple[RetrievedChunk, ...]
    filtered_out_count: int
    collection_empty: bool
    message: str

    @property
    def has_results(self) -> bool:
        """Return True when at least one relevant chunk passed threshold filtering."""
        return len(self.chunks) > 0


class PolicyRetriever:
    """Retrieves relevant HR and IT policy chunks from ChromaDB."""

    def __init__(
        self,
        vector_store: PolicyVectorStore,
        embedder: QueryEmbeddingProvider,
        *,
        top_k: int = DEFAULT_TOP_K,
        max_distance: float = DEFAULT_MAX_DISTANCE,
    ) -> None:
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}.")
        if max_distance < 0:
            raise ValueError(f"max_distance must be non-negative, got {max_distance}.")

        self.vector_store = vector_store
        self.embedder = embedder
        self.top_k = top_k
        self.max_distance = max_distance

    def retrieve(
        self,
        question: str,
        *,
        top_k: int | None = None,
        document_type: str | None = None,
        max_distance: float | None = None,
    ) -> RetrievalResult:
        """Retrieve relevant policy chunks for an employee question."""
        cleaned_query = question.strip()
        if not cleaned_query:
            return RetrievalResult(
                query="",
                chunks=(),
                filtered_out_count=0,
                collection_empty=self.vector_store.count() == 0,
                message="Please enter a non-empty HR or IT question.",
            )

        if self.vector_store.count() == 0:
            return RetrievalResult(
                query=cleaned_query,
                chunks=(),
                filtered_out_count=0,
                collection_empty=True,
                message=(
                    "The policy vector database is empty. Please ingest HR/IT policy "
                    "documents before asking questions."
                ),
            )

        effective_k = top_k if top_k is not None else self.top_k
        effective_threshold = (
            max_distance if max_distance is not None else self.max_distance
        )

        normalized_filter: str | None = None
        if document_type and document_type.strip().upper() in {"HR", "IT", "GENERAL"}:
            normalized_filter = document_type.strip().upper()

        query_vector = self.embedder.embed_query(cleaned_query)
        raw_matches = self.vector_store.query(
            query_vector,
            top_k=effective_k,
            document_type=normalized_filter,
        )

        relevant: list[RetrievedChunk] = []
        filtered_out = 0

        for match in raw_matches:
            if match.distance > effective_threshold:
                filtered_out += 1
                continue

            meta = match.metadata
            raw_page = meta.get("page_number")
            page_num = int(raw_page) if isinstance(raw_page, (int, float)) else None

            relevant.append(
                RetrievedChunk(
                    chunk_id=str(meta.get("chunk_id") or match.chunk_id),
                    text=match.text,
                    document_name=str(meta.get("document_name") or ""),
                    document_type=str(meta.get("document_type") or "GENERAL"),
                    source_file=str(meta.get("source_file") or ""),
                    page_number=page_num,
                    section=str(meta.get("section") or "General"),
                    distance=float(match.distance),
                    similarity_score=round(max(0.0, 1.0 - float(match.distance)), 4),
                )
            )

        if not relevant:
            logger.info(
                "No relevant policy chunks passed threshold %.3f for query (%d filtered).",
                effective_threshold,
                filtered_out,
            )
            return RetrievalResult(
                query=cleaned_query,
                chunks=(),
                filtered_out_count=filtered_out,
                collection_empty=False,
                message=(
                    "No sufficiently relevant HR or IT policy sections were found for "
                    "this question."
                ),
            )

        logger.info(
            "Retrieved %d relevant chunk(s) (filtered=%d) for query.",
            len(relevant),
            filtered_out,
        )
        return RetrievalResult(
            query=cleaned_query,
            chunks=tuple(relevant),
            filtered_out_count=filtered_out,
            collection_empty=False,
            message=f"Retrieved {len(relevant)} relevant policy chunk(s).",
        )
