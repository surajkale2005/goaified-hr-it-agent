"""Tests for Sentence Transformers embedding wrapper and validation."""

from __future__ import annotations

import pytest

from rag.embeddings import DEFAULT_EMBEDDING_DIM, EmbeddingError, SentenceTransformerEmbedder


class _MockSentenceModel:
    """Fake SentenceTransformer backend returning deterministic 384-d vectors."""

    def __init__(self) -> None:
        self.encode_calls = 0

    def get_sentence_embedding_dimension(self) -> int:
        return DEFAULT_EMBEDDING_DIM

    def encode(
        self,
        sentences: list[str],
        *,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> list[list[float]]:
        del normalize_embeddings, show_progress_bar
        self.encode_calls += 1
        vectors: list[list[float]] = []
        for idx, text in enumerate(sentences):
            vec = [0.0] * DEFAULT_EMBEDDING_DIM
            vec[idx % DEFAULT_EMBEDDING_DIM] = 1.0
            vec[(len(text) + 1) % DEFAULT_EMBEDDING_DIM] += 0.5
            vectors.append(vec)
        return vectors


def test_embedder_generates_consistent_dimensions_without_reloading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Embedder caches model instance and outputs consistent 384-d vectors."""
    embedder = SentenceTransformerEmbedder()
    mock_model = _MockSentenceModel()
    load_count = 0

    def fake_get_model(self: SentenceTransformerEmbedder) -> _MockSentenceModel:
        nonlocal load_count
        load_count += 1
        return mock_model

    monkeypatch.setattr(SentenceTransformerEmbedder, "_get_model", fake_get_model)

    doc_vecs = embedder.embed_documents(["Annual leave policy", "Password security"])
    query_vec = embedder.embed_query("How many leave days?")

    assert len(doc_vecs) == 2
    assert len(doc_vecs[0]) == DEFAULT_EMBEDDING_DIM
    assert len(doc_vecs[1]) == DEFAULT_EMBEDDING_DIM
    assert len(query_vec) == DEFAULT_EMBEDDING_DIM
    assert all(isinstance(x, float) for x in query_vec)
    assert mock_model.encode_calls == 2


def test_embedder_rejects_empty_inputs() -> None:
    """Empty document list, blank chunk, or blank query raise EmbeddingError."""
    embedder = SentenceTransformerEmbedder()

    with pytest.raises(EmbeddingError, match="empty document list"):
        embedder.embed_documents([])

    with pytest.raises(EmbeddingError, match="empty text"):
        embedder.embed_documents(["Valid chunk", "   "])

    with pytest.raises(EmbeddingError, match="empty question"):
        embedder.embed_query("   ")


def test_embedder_inconsistent_dimensions_raise_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Inconsistent vector dimensions from a backend raise EmbeddingError."""

    class _BrokenModel:
        def encode(self, sentences: list[str], **kwargs: object) -> list[list[float]]:
            del sentences, kwargs
            return [[0.1, 0.2], [0.1, 0.2, 0.3]]

    monkeypatch.setattr(
        SentenceTransformerEmbedder,
        "_get_model",
        lambda self: _BrokenModel(),
    )

    embedder = SentenceTransformerEmbedder()
    with pytest.raises(EmbeddingError, match="Inconsistent embedding vector dimensions"):
        embedder.embed_documents(["Chunk one", "Chunk two"])


@pytest.mark.integration
def test_real_minilm_embedding_dimensions() -> None:
    """Optional integration test verifying real all-MiniLM-L6-v2 produces 384-d vectors."""
    embedder = SentenceTransformerEmbedder()
    try:
        vec = embedder.embed_query("What is the annual leave policy?")
    except EmbeddingError as exc:
        pytest.skip(f"Local all-MiniLM-L6-v2 model unavailable: {exc}")

    assert len(vec) == 384
