"""Tests for ChromaDB persistence, retrieval threshold, and metadata filtering."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from config.settings import POLICIES_DIR
from rag.chunking import DocumentChunk
from rag.embeddings import EmbeddingError, SentenceTransformerEmbedder
from rag.ingestion import ingest_directory
from rag.retriever import DEFAULT_MAX_DISTANCE, PolicyRetriever
from rag.vector_store import PolicyVectorStore


class _TopicFakeEmbedder:
    """Deterministic embedder mapping HR, IT, and unrelated topics to orthogonal vectors."""

    @staticmethod
    def _encode_one(text: str) -> list[float]:
        lowered = text.lower()
        if any(tok in lowered for tok in ("leave", "sick", "onboarding", "remote", "hr")):
            raw = [1.0, 0.05, 0.0, 0.0]
        elif any(tok in lowered for tok in ("password", "laptop", "mfa", "vpn", "it")):
            raw = [0.05, 1.0, 0.0, 0.0]
        else:
            raw = [0.0, 0.0, 1.0, 0.0]
        norm = math.sqrt(sum(v * v for v in raw))
        return [v / norm for v in raw]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._encode_one(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._encode_one(text)


def _sample_chunks() -> list[DocumentChunk]:
    return [
        DocumentChunk(
            chunk_id="hr_policy_txt_0000",
            text="Employees accrue 20 paid annual leave days per calendar year.",
            document_name="hr_policy.txt",
            document_type="HR",
            source_file="data/policies/hr_policy.txt",
            page_number=None,
            section="1. ANNUAL LEAVE POLICY",
            chunk_index=0,
            document_hash="hash_hr",
        ),
        DocumentChunk(
            chunk_id="it_policy_txt_0000",
            text="Corporate accounts require a minimum 14-character password and MFA.",
            document_name="it_policy.txt",
            document_type="IT",
            source_file="data/policies/it_policy.txt",
            page_number=2,
            section="1. PASSWORD SECURITY",
            chunk_index=0,
            document_hash="hash_it",
        ),
    ]


def test_vector_store_persists_across_reopen_and_retrieves_matches(tmp_path: Path) -> None:
    """Inserted chunks persist on disk across PolicyVectorStore instances."""
    db_dir = tmp_path / "chroma_db"
    embedder = _TopicFakeEmbedder()
    chunks = _sample_chunks()

    store_writer = PolicyVectorStore(db_dir)
    store_writer.upsert_chunks(chunks, embedder.embed_documents([c.text for c in chunks]))

    # Re-open from the same directory to verify persistence.
    store_reader = PolicyVectorStore(db_dir)
    assert store_reader.count() == 2
    stats = store_reader.get_stats()
    assert stats.document_names == ("hr_policy.txt", "it_policy.txt")

    retriever = PolicyRetriever(store_reader, embedder, top_k=4, max_distance=0.4)
    result = retriever.retrieve("How many annual leave days are allowed?")

    assert result.has_results is True
    assert len(result.chunks) == 1
    assert result.chunks[0].document_name == "hr_policy.txt"
    assert result.chunks[0].section == "1. ANNUAL LEAVE POLICY"
    assert result.chunks[0].page_number is None


def test_retriever_supports_hr_and_it_metadata_filtering(tmp_path: Path) -> None:
    """Filtering by document_type restricts retrieval strictly to HR or IT chunks."""
    embedder = _TopicFakeEmbedder()
    store = PolicyVectorStore(tmp_path / "chroma_db")
    chunks = _sample_chunks()
    store.upsert_chunks(chunks, embedder.embed_documents([c.text for c in chunks]))

    retriever = PolicyRetriever(store, embedder, top_k=4, max_distance=1.5)
    it_only = retriever.retrieve("What is the password policy?", document_type="IT")

    assert it_only.has_results is True
    assert all(chunk.document_type == "IT" for chunk in it_only.chunks)
    assert it_only.chunks[0].page_number == 2


def test_retriever_returns_no_results_for_empty_db_and_unrelated_query(tmp_path: Path) -> None:
    """Empty collections and above-threshold unrelated queries return zero chunks."""
    embedder = _TopicFakeEmbedder()
    empty_store = PolicyVectorStore(tmp_path / "empty_chroma")
    empty_retriever = PolicyRetriever(empty_store, embedder)

    empty_res = empty_retriever.retrieve("What is the sick leave policy?")
    assert empty_res.has_results is False
    assert empty_res.collection_empty is True

    populated_store = PolicyVectorStore(tmp_path / "pop_chroma")
    chunks = _sample_chunks()
    populated_store.upsert_chunks(chunks, embedder.embed_documents([c.text for c in chunks]))

    strict_retriever = PolicyRetriever(populated_store, embedder, top_k=4, max_distance=0.4)
    unrelated = strict_retriever.retrieve("Who won the World Cup?")
    assert unrelated.has_results is False
    assert unrelated.collection_empty is False
    assert unrelated.filtered_out_count >= 1


@pytest.mark.integration
def test_real_minilm_ingestion_and_calibrated_retrieval(tmp_path: Path) -> None:
    """End-to-end integration test with real all-MiniLM-L6-v2 and sample policies."""
    embedder = SentenceTransformerEmbedder()
    try:
        embedder.embed_query("warmup")
    except EmbeddingError as exc:
        pytest.skip(f"Local all-MiniLM-L6-v2 model unavailable: {exc}")

    db_dir = tmp_path / "chroma_db"
    store = PolicyVectorStore(db_dir)
    results = ingest_directory(POLICIES_DIR, vector_store=store, embedder=embedder)
    assert len(results) == 2
    assert all(r.status == "ingested" for r in results)

    # Re-open store from disk to verify persistence across instances.
    reopened_store = PolicyVectorStore(db_dir)
    retriever = PolicyRetriever(
        reopened_store,
        embedder,
        top_k=4,
        max_distance=DEFAULT_MAX_DISTANCE,
    )

    hr_res = retriever.retrieve("How many annual leave days are employees allowed?")
    assert hr_res.has_results is True
    assert hr_res.chunks[0].document_name == "hr_policy.txt"
    assert "ANNUAL LEAVE" in hr_res.chunks[0].section

    it_res = retriever.retrieve("What is the minimum password length required?")
    assert it_res.has_results is True
    assert it_res.chunks[0].document_name == "it_policy.txt"
    assert "PASSWORD" in it_res.chunks[0].section

    unrelated_res = retriever.retrieve("Who won the 2022 FIFA World Cup?")
    assert unrelated_res.has_results is False

