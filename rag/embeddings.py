"""Local Sentence Transformers embedding generation for NEXUS HR & IT."""

from __future__ import annotations

import logging
from threading import Lock
from typing import Any

logger = logging.getLogger("nexus.rag.embeddings")

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_EMBEDDING_DIM = 384


class EmbeddingError(RuntimeError):
    """Raised when the embedding model fails to load or encode input."""


_MODEL_CACHE: dict[tuple[str, str], Any] = {}
_CACHE_LOCK = Lock()


class SentenceTransformerEmbedder:
    """Lazy-loading, cached wrapper around SentenceTransformer on CPU."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        device: str = "cpu",
    ) -> None:
        self.model_name = model_name.strip() or DEFAULT_EMBEDDING_MODEL
        self.device = device.strip() or "cpu"

    def _get_model(self) -> Any:
        """Load the SentenceTransformer model once and cache it across calls."""
        cache_key = (self.model_name, self.device)
        with _CACHE_LOCK:
            cached = _MODEL_CACHE.get(cache_key)
            if cached is not None:
                return cached

            try:
                from sentence_transformers import SentenceTransformer

                logger.info(
                    "Loading embedding model '%s' on device '%s'.",
                    self.model_name,
                    self.device,
                )
                try:
                    # Prefer local cache first so offline/cached startups avoid Hub retries.
                    model = SentenceTransformer(
                        self.model_name,
                        device=self.device,
                        local_files_only=True,
                    )
                except Exception:
                    model = SentenceTransformer(
                        self.model_name,
                        device=self.device,
                        local_files_only=False,
                    )
            except Exception as exc:
                raise EmbeddingError(
                    f"Failed to load embedding model '{self.model_name}': {exc}"
                ) from exc

            _MODEL_CACHE[cache_key] = model
            return model

    @property
    def embedding_dimension(self) -> int:
        """Return the embedding vector dimension of the loaded model."""
        model = self._get_model()
        dim = model.get_sentence_embedding_dimension()
        return int(dim) if dim is not None else DEFAULT_EMBEDDING_DIM

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Generate normalized embedding vectors for a list of document chunks."""
        if not texts:
            raise EmbeddingError("Cannot generate embeddings for an empty document list.")

        cleaned = [text.strip() for text in texts]
        if any(not item for item in cleaned):
            raise EmbeddingError("Document chunks contain empty text.")

        model = self._get_model()
        try:
            vectors = model.encode(
                cleaned,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            result = [[float(val) for val in row] for row in vectors]
        except Exception as exc:
            raise EmbeddingError(f"Failed to encode document chunks: {exc}") from exc

        self._validate_dimensions(result)
        logger.debug("Generated %d document embeddings (dim=%d).", len(result), len(result[0]))
        return result

    def embed_query(self, text: str) -> list[float]:
        """Generate a normalized embedding vector for an employee question."""
        cleaned = text.strip()
        if not cleaned:
            raise EmbeddingError("Cannot generate an embedding for an empty question.")

        model = self._get_model()
        try:
            vector = model.encode(
                [cleaned],
                normalize_embeddings=True,
                show_progress_bar=False,
            )[0]
            result = [float(val) for val in vector]
        except Exception as exc:
            raise EmbeddingError(f"Failed to encode query text: {exc}") from exc

        self._validate_dimensions([result])
        return result

    @staticmethod
    def _validate_dimensions(vectors: list[list[float]]) -> None:
        """Ensure every generated vector shares the same non-zero dimension."""
        if not vectors or not vectors[0]:
            raise EmbeddingError("Embedding output is empty.")
        expected_dim = len(vectors[0])
        if any(len(vec) != expected_dim for vec in vectors):
            raise EmbeddingError("Inconsistent embedding vector dimensions detected.")


def get_embedder(
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    device: str = "cpu",
) -> SentenceTransformerEmbedder:
    """Return a configured ``SentenceTransformerEmbedder`` instance."""
    return SentenceTransformerEmbedder(model_name=model_name, device=device)
