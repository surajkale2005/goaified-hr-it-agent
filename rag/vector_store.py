"""Persistent ChromaDB vector store wrapper for NEXUS HR & IT policies."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import chromadb

from rag.chunking import DocumentChunk

logger = logging.getLogger("nexus.rag.vector_store")

DEFAULT_COLLECTION_NAME = "nexus_hr_it_policies"


class VectorStoreError(RuntimeError):
    """Raised when ChromaDB initialization, upsert, or query fails."""


@dataclass(frozen=True)
class VectorSearchMatch:
    """A single similarity search match returned by ChromaDB."""

    chunk_id: str
    text: str
    metadata: dict[str, str | int]
    distance: float


@dataclass(frozen=True)
class CollectionStats:
    """Summary statistics for the active ChromaDB policy collection."""

    collection_name: str
    persist_dir: str
    total_chunks: int
    document_names: tuple[str, ...]
    document_counts_by_type: dict[str, int]


class PolicyVectorStore:
    """Manages persistent ChromaDB storage and similarity search for policy chunks."""

    def __init__(
        self,
        persist_dir: Path | str,
        collection_name: str = DEFAULT_COLLECTION_NAME,
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.collection_name = collection_name.strip() or DEFAULT_COLLECTION_NAME
        self._client: Any = None
        self._collection: Any = None

    def _get_collection(self) -> Any:
        """Lazily initialize the persistent ChromaDB client and cosine collection."""
        if self._collection is not None:
            return self._collection

        try:
            self.persist_dir.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(self.persist_dir))
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            return self._collection
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to initialize ChromaDB at '{self.persist_dir}': {exc}"
            ) from exc

    def count(self) -> int:
        """Return the number of indexed chunks in the collection."""
        collection = self._get_collection()
        try:
            return int(collection.count())
        except Exception as exc:
            raise VectorStoreError(f"Failed to count ChromaDB records: {exc}") from exc

    def get_document_hash(self, document_name: str) -> str | None:
        """Return stored document_hash for ``document_name``, or None if not indexed."""
        collection = self._get_collection()
        try:
            result = collection.get(
                where={"document_name": document_name},
                include=["metadatas"],
                limit=1,
            )
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to check existing document '{document_name}': {exc}"
            ) from exc

        metadatas = result.get("metadatas") or []
        if not metadatas:
            return None
        first_meta = metadatas[0] or {}
        doc_hash = first_meta.get("document_hash")
        return str(doc_hash) if doc_hash else None

    def delete_document(self, document_name: str) -> int:
        """Delete all chunks belonging to ``document_name`` and return deleted count."""
        collection = self._get_collection()
        try:
            existing = collection.get(
                where={"document_name": document_name},
                include=[],
            )
            ids = list(existing.get("ids") or [])
            if ids:
                collection.delete(ids=ids)
                logger.info(
                    "Removed %d stale chunk(s) for '%s'.",
                    len(ids),
                    document_name,
                )
            return len(ids)
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to delete chunks for '{document_name}': {exc}"
            ) from exc

    def upsert_chunks(
        self,
        chunks: Sequence[DocumentChunk],
        embeddings: Sequence[Sequence[float]],
    ) -> None:
        """Insert or update document chunks, embeddings, and metadata in ChromaDB."""
        if not chunks:
            return
        if len(chunks) != len(embeddings):
            raise VectorStoreError(
                f"Chunk count ({len(chunks)}) does not match embedding count ({len(embeddings)})."
            )

        collection = self._get_collection()
        ids = [chunk.chunk_id for chunk in chunks]
        documents = [chunk.text for chunk in chunks]
        metadatas = [chunk.to_metadata() for chunk in chunks]
        vector_list = [[float(v) for v in vec] for vec in embeddings]

        try:
            collection.upsert(
                ids=ids,
                documents=documents,
                embeddings=vector_list,
                metadatas=metadatas,
            )
        except Exception as exc:
            raise VectorStoreError(f"Failed to upsert chunks into ChromaDB: {exc}") from exc

    def query(
        self,
        query_embedding: Sequence[float],
        *,
        top_k: int = 4,
        document_type: str | None = None,
    ) -> list[VectorSearchMatch]:
        """Search for the most similar chunks, optionally filtered by document_type."""
        if top_k <= 0:
            raise VectorStoreError(f"top_k must be positive, got {top_k}.")

        total = self.count()
        if total == 0:
            return []

        collection = self._get_collection()
        where_filter: dict[str, str] | None = None
        if document_type:
            normalized = document_type.strip().upper()
            if normalized in {"HR", "IT", "GENERAL"}:
                where_filter = {"document_type": normalized}

        # When filtering, inspect how many matching items exist so n_results never exceeds matches.
        if where_filter is not None:
            try:
                matching = collection.get(where=where_filter, include=[])
                available = len(matching.get("ids") or [])
            except Exception as exc:
                raise VectorStoreError(
                    f"Failed to filter ChromaDB collection: {exc}"
                ) from exc
            if available == 0:
                return []
            n_results = min(top_k, available)
        else:
            n_results = min(top_k, total)

        try:
            raw = collection.query(
                query_embeddings=[[float(v) for v in query_embedding]],
                n_results=n_results,
                where=where_filter,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            raise VectorStoreError(f"ChromaDB similarity query failed: {exc}") from exc

        ids = (raw.get("ids") or [[]])[0]
        docs = (raw.get("documents") or [[]])[0]
        metas = (raw.get("metadatas") or [[]])[0]
        dists = (raw.get("distances") or [[]])[0]

        matches: list[VectorSearchMatch] = []
        for chunk_id, doc_text, meta, dist in zip(ids, docs, metas, dists):
            clean_meta: dict[str, str | int] = dict(meta or {})
            matches.append(
                VectorSearchMatch(
                    chunk_id=str(chunk_id),
                    text=str(doc_text or ""),
                    metadata=clean_meta,
                    distance=float(dist),
                )
            )
        return matches

    def get_stats(self) -> CollectionStats:
        """Return collection counts and unique indexed document names."""
        collection = self._get_collection()
        try:
            total = int(collection.count())
            if total == 0:
                return CollectionStats(
                    collection_name=self.collection_name,
                    persist_dir=str(self.persist_dir),
                    total_chunks=0,
                    document_names=(),
                    document_counts_by_type={},
                )
            records = collection.get(include=["metadatas"])
        except Exception as exc:
            raise VectorStoreError(f"Failed to collect ChromaDB statistics: {exc}") from exc

        doc_names: set[str] = set()
        docs_by_type: dict[str, set[str]] = {}
        for meta in records.get("metadatas") or []:
            if not meta:
                continue
            doc_name = str(meta.get("document_name", "")).strip()
            doc_type = str(meta.get("document_type", "GENERAL")).strip()
            if doc_name:
                doc_names.add(doc_name)
                docs_by_type.setdefault(doc_type, set()).add(doc_name)

        counts_by_type = {dtype: len(names) for dtype, names in sorted(docs_by_type.items())}
        return CollectionStats(
            collection_name=self.collection_name,
            persist_dir=str(self.persist_dir),
            total_chunks=total,
            document_names=tuple(sorted(doc_names)),
            document_counts_by_type=counts_by_type,
        )
