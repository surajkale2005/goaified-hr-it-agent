"""End-to-end document ingestion orchestration into ChromaDB."""

from __future__ import annotations

import logging
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

from rag.chunking import chunk_pages, compute_document_hash
from rag.document_loader import SUPPORTED_EXTENSIONS, DocumentLoadError, load_document
from rag.vector_store import PolicyVectorStore

logger = logging.getLogger("nexus.rag.ingestion")


class EmbeddingProvider(Protocol):
    """Protocol implemented by SentenceTransformerEmbedder and deterministic test fakes."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Generate embedding vectors for a batch of document texts."""


@dataclass(frozen=True)
class IngestionResult:
    """Outcome summary for ingesting a single policy file."""

    document_name: str
    status: Literal["ingested", "updated", "skipped_duplicate", "failed"]
    chunks_created: int
    message: str


def ingest_document(
    file_path: Path | str,
    *,
    vector_store: PolicyVectorStore,
    embedder: EmbeddingProvider,
    chunk_size: int = 700,
    chunk_overlap: int = 100,
    document_name: str | None = None,
    document_type: str | None = None,
    source_file: str | None = None,
) -> IngestionResult:
    """Load, chunk, embed, and store a policy document with duplicate protection.

    If an identical document fingerprint already exists for ``document_name``,
    ingestion is skipped to prevent duplicates. If the content changed, older
    chunks for that document are replaced cleanly.
    """
    path = Path(file_path)
    resolved_name = (document_name or path.name).strip()

    try:
        pages = load_document(
            path,
            document_name=resolved_name,
            document_type=document_type,
            source_file=source_file,
        )
    except DocumentLoadError as exc:
        logger.warning("Document load failed for '%s': %s", resolved_name, exc)
        return IngestionResult(
            document_name=resolved_name,
            status="failed",
            chunks_created=0,
            message=str(exc),
        )

    doc_hash = compute_document_hash(pages)
    existing_hash = vector_store.get_document_hash(resolved_name)

    if existing_hash == doc_hash:
        logger.info(
            "Skipping duplicate ingestion for '%s' (matching content hash).",
            resolved_name,
        )
        return IngestionResult(
            document_name=resolved_name,
            status="skipped_duplicate",
            chunks_created=0,
            message=f"'{resolved_name}' is already indexed with identical content.",
        )

    chunks = chunk_pages(
        pages,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    if not chunks:
        return IngestionResult(
            document_name=resolved_name,
            status="failed",
            chunks_created=0,
            message=f"No chunks were produced for '{resolved_name}'.",
        )

    embeddings = embedder.embed_documents([chunk.text for chunk in chunks])

    is_update = existing_hash is not None
    if is_update:
        vector_store.delete_document(resolved_name)

    vector_store.upsert_chunks(chunks, embeddings)
    status: Literal["ingested", "updated"] = "updated" if is_update else "ingested"
    action_word = "Updated" if is_update else "Ingested"

    logger.info(
        "%s '%s' (%d chunks) into collection '%s'.",
        action_word,
        resolved_name,
        len(chunks),
        vector_store.collection_name,
    )
    return IngestionResult(
        document_name=resolved_name,
        status=status,
        chunks_created=len(chunks),
        message=f"{action_word} '{resolved_name}' ({len(chunks)} chunks).",
    )


def ingest_directory(
    directory: Path | str,
    *,
    vector_store: PolicyVectorStore,
    embedder: EmbeddingProvider,
    chunk_size: int = 700,
    chunk_overlap: int = 100,
) -> list[IngestionResult]:
    """Ingest all supported TXT and PDF documents in a directory."""
    dir_path = Path(directory)
    if not dir_path.is_dir():
        raise DocumentLoadError(f"Policy directory does not exist: '{dir_path}'.")

    files = sorted(
        path
        for path in dir_path.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    results: list[IngestionResult] = []
    for file_path in files:
        results.append(
            ingest_document(
                file_path,
                vector_store=vector_store,
                embedder=embedder,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                source_file=f"data/policies/{file_path.name}",
            )
        )
    return results


def sanitize_upload_filename(raw_filename: str) -> str:
    """Extract a safe single-segment filename without path traversal characters."""
    base_name = Path(raw_filename.replace("\\", "/")).name.strip()
    if not base_name or base_name in {".", ".."}:
        raise DocumentLoadError("Uploaded filename is invalid.")

    suffix = Path(base_name).suffix.lower()
    stem = Path(base_name).stem
    safe_stem = re.sub(r"[^a-zA-Z0-9._-]+", "_", stem).strip("._-") or "uploaded_policy"
    return f"{safe_stem}{suffix}"


def ingest_uploaded_bytes(
    *,
    raw_filename: str,
    file_bytes: bytes,
    vector_store: PolicyVectorStore,
    embedder: EmbeddingProvider,
    max_size_bytes: int = 5 * 1024 * 1024,
    chunk_size: int = 700,
    chunk_overlap: int = 100,
    document_type: str | None = None,
) -> IngestionResult:
    """Validate and safely ingest uploaded TXT or PDF bytes via a temp directory."""
    try:
        safe_name = sanitize_upload_filename(raw_filename)
    except DocumentLoadError as exc:
        return IngestionResult(
            document_name=raw_filename or "unknown",
            status="failed",
            chunks_created=0,
            message=str(exc),
        )

    ext = Path(safe_name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        return IngestionResult(
            document_name=safe_name,
            status="failed",
            chunks_created=0,
            message=f"Unsupported file type '{ext or '<none>'}'. Allowed: {supported}.",
        )

    if not file_bytes or len(file_bytes) == 0:
        return IngestionResult(
            document_name=safe_name,
            status="failed",
            chunks_created=0,
            message=f"Uploaded file '{safe_name}' is empty.",
        )

    if len(file_bytes) > max_size_bytes:
        max_mb = max_size_bytes / (1024 * 1024)
        return IngestionResult(
            document_name=safe_name,
            status="failed",
            chunks_created=0,
            message=f"Uploaded file '{safe_name}' exceeds the {max_mb:.1f} MB size limit.",
        )

    with tempfile.TemporaryDirectory(prefix="nexus_upload_") as tmp_dir:
        staged_path = Path(tmp_dir) / safe_name
        staged_path.write_bytes(file_bytes)
        return ingest_document(
            staged_path,
            vector_store=vector_store,
            embedder=embedder,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            document_name=safe_name,
            document_type=document_type,
            source_file=f"uploaded/{safe_name}",
        )

