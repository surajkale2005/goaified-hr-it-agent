"""Text chunking with overlap and full metadata preservation for RAG."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Sequence

from rag.document_loader import LoadedDocumentPage

_SECTION_PATTERN = re.compile(
    r"^(?:\d+\.\s+[A-Z0-9][A-Z0-9 &/\-()]{2,}|[A-Z][A-Z0-9 &/\-()]{4,})$"
)


@dataclass(frozen=True)
class DocumentChunk:
    """A single chunk of policy text with traceable source metadata."""

    chunk_id: str
    text: str
    document_name: str
    document_type: str
    source_file: str
    page_number: int | None
    section: str
    chunk_index: int
    document_hash: str

    def to_metadata(self) -> dict[str, str | int]:
        """Convert chunk metadata into ChromaDB-compatible flat primitives."""
        metadata: dict[str, str | int] = {
            "chunk_id": self.chunk_id,
            "document_name": self.document_name,
            "document_type": self.document_type,
            "source_file": self.source_file,
            "section": self.section,
            "chunk_index": self.chunk_index,
            "document_hash": self.document_hash,
        }
        if self.page_number is not None:
            metadata["page_number"] = self.page_number
        return metadata


def compute_document_hash(pages: Sequence[LoadedDocumentPage]) -> str:
    """Compute a deterministic SHA-256 fingerprint across all pages of a document."""
    hasher = hashlib.sha256()
    for page in pages:
        hasher.update(page.text.encode("utf-8"))
        hasher.update(b"\n---PAGE---\n")
    return hasher.hexdigest()


def _slugify_doc_name(document_name: str) -> str:
    """Create a stable ASCII identifier prefix from a document filename."""
    stem = re.sub(r"[^a-zA-Z0-9]+", "_", document_name.lower()).strip("_")
    return stem or "document"


def _detect_section(text: str, fallback: str) -> str:
    """Detect the latest section heading inside a chunk, preserving fallback if none."""
    detected = fallback
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or set(line) <= {"=", "-", "*"}:
            continue
        if "FICTIONAL DEMONSTRATION" in line or "END OF FICTIONAL" in line:
            continue
        if _SECTION_PATTERN.match(line):
            detected = line.rstrip(":")
    return detected


def _find_split_end(text: str, start: int, max_end: int) -> int:
    """Choose a clean boundary near max_end (paragraph, newline, sentence, or space)."""
    if max_end >= len(text):
        return len(text)

    window_start = start + max(1, (max_end - start) // 2)
    for delimiter in ("\n\n", "\n", ". ", " "):
        pos = text.rfind(delimiter, window_start, max_end)
        if pos != -1:
            return pos + (1 if delimiter in {"\n\n", "\n"} else len(delimiter))
    return max_end


def chunk_text(
    text: str,
    *,
    chunk_size: int = 700,
    chunk_overlap: int = 100,
) -> list[str]:
    """Split text into overlapping chunks without discarding content.

    Args:
        text: Input document text.
        chunk_size: Maximum character length per chunk (default 700).
        chunk_overlap: Number of overlapping characters between consecutive chunks (default 100).

    Returns:
        List of non-empty chunk strings.

    Raises:
        ValueError: If ``chunk_size <= 0`` or ``chunk_overlap`` is outside ``[0, chunk_size)``.
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be >= 0 and < chunk_size ({chunk_size})."
        )

    cleaned = text.strip()
    if not cleaned:
        return []

    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    text_len = len(cleaned)

    while start < text_len:
        max_end = min(start + chunk_size, text_len)
        end = _find_split_end(cleaned, start, max_end)
        if end <= start:
            end = max_end

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= text_len:
            break

        next_start = max(end - chunk_overlap, start + 1)
        start = next_start

    return chunks


def chunk_pages(
    pages: Sequence[LoadedDocumentPage],
    *,
    chunk_size: int = 700,
    chunk_overlap: int = 100,
) -> list[DocumentChunk]:
    """Chunk loaded document pages while preserving full source and page metadata."""
    if not pages:
        return []

    doc_hash = compute_document_hash(pages)
    all_chunks: list[DocumentChunk] = []
    global_index = 0
    current_section = "General"

    for page in pages:
        page_texts = chunk_text(
            page.text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        doc_slug = _slugify_doc_name(page.document_name)
        page_label = f"p{page.page_number}" if page.page_number is not None else "txt"

        for piece in page_texts:
            current_section = _detect_section(piece, current_section)
            chunk_id = f"{doc_slug}_{page_label}_{global_index:04d}"
            all_chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    text=piece,
                    document_name=page.document_name,
                    document_type=page.document_type,
                    source_file=page.source_file,
                    page_number=page.page_number,
                    section=current_section,
                    chunk_index=global_index,
                    document_hash=doc_hash,
                )
            )
            global_index += 1

    return all_chunks
