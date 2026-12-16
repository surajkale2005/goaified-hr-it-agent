"""Traceable source citation builder for RAG policy answers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from rag.retriever import RetrievedChunk


@dataclass(frozen=True)
class SourceCitation:
    """A verified, non-fabricated source reference tied to a retrieved chunk."""

    index: int
    document_name: str
    page_number: int | None
    section: str
    chunk_id: str
    source_file: str

    def to_dict(self) -> dict[str, str | int | None]:
        """Serialize the citation to a plain dictionary."""
        return {
            "index": self.index,
            "document_name": self.document_name,
            "page_number": self.page_number,
            "section": self.section,
            "chunk_id": self.chunk_id,
            "source_file": self.source_file,
        }


def build_citations(chunks: Sequence[RetrievedChunk]) -> list[SourceCitation]:
    """Build ordered, deduplicated citations from verified retrieved chunks.

    Chunks missing ``document_name`` or ``chunk_id`` are skipped rather than
    fabricating metadata. ``page_number`` remains ``None`` when unavailable
    (for example in TXT documents).
    """
    citations: list[SourceCitation] = []
    seen_chunk_ids: set[str] = set()

    for chunk in chunks:
        doc_name = chunk.document_name.strip()
        chunk_id = chunk.chunk_id.strip()
        if not doc_name or not chunk_id or chunk_id in seen_chunk_ids:
            continue

        seen_chunk_ids.add(chunk_id)
        citations.append(
            SourceCitation(
                index=len(citations) + 1,
                document_name=doc_name,
                page_number=chunk.page_number,
                section=chunk.section.strip() or "General",
                chunk_id=chunk_id,
                source_file=chunk.source_file.strip() or doc_name,
            )
        )

    return citations


def format_citations(citations: Sequence[SourceCitation]) -> str:
    """Format verified citations into a readable multi-line block."""
    if not citations:
        return "No verified policy sources available."

    lines: list[str] = []
    for citation in citations:
        lines.append(f"[{citation.index}] {citation.document_name}")
        if citation.page_number is not None:
            lines.append(f"    Page: {citation.page_number}")
        lines.append(f"    Section: {citation.section}")
        lines.append(f"    Chunk ID: {citation.chunk_id}")
        lines.append(f"    Source: {citation.source_file}")
    return "\n".join(lines)
