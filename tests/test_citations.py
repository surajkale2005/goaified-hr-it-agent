"""Tests for traceable, non-fabricated RAG source citations."""

from __future__ import annotations

from rag.citations import build_citations, format_citations
from rag.retriever import RetrievedChunk


def test_build_citations_preserves_real_metadata_and_deduplicates() -> None:
    """Citations preserve document name, optional page number, section, and chunk ID."""
    chunks = [
        RetrievedChunk(
            chunk_id="hr_policy_txt_0001",
            text="20 paid annual leave days.",
            document_name="hr_policy.txt",
            document_type="HR",
            source_file="data/policies/hr_policy.txt",
            page_number=None,
            section="1. ANNUAL LEAVE POLICY",
            distance=0.25,
            similarity_score=0.75,
        ),
        RetrievedChunk(
            chunk_id="hr_policy_txt_0001",
            text="Duplicate chunk should be ignored.",
            document_name="hr_policy.txt",
            document_type="HR",
            source_file="data/policies/hr_policy.txt",
            page_number=None,
            section="1. ANNUAL LEAVE POLICY",
            distance=0.25,
            similarity_score=0.75,
        ),
        RetrievedChunk(
            chunk_id="it_guide_pdf_p3_0002",
            text="Minimum 14-character passphrase.",
            document_name="it_guide.pdf",
            document_type="IT",
            source_file="uploaded/it_guide.pdf",
            page_number=3,
            section="1. PASSWORD SECURITY",
            distance=0.31,
            similarity_score=0.69,
        ),
    ]

    citations = build_citations(chunks)
    assert len(citations) == 2

    assert citations[0].index == 1
    assert citations[0].document_name == "hr_policy.txt"
    assert citations[0].page_number is None

    assert citations[1].index == 2
    assert citations[1].document_name == "it_guide.pdf"
    assert citations[1].page_number == 3

    formatted = format_citations(citations)
    assert "[1] hr_policy.txt" in formatted
    assert "Chunk ID: hr_policy_txt_0001" in formatted
    assert "Page: 3" in formatted
    # TXT citation must never fabricate a page line.
    txt_block = formatted.split("[2]")[0]
    assert "Page:" not in txt_block


def test_build_citations_skips_incomplete_sources() -> None:
    """Chunks without document_name or chunk_id never become fabricated citations."""
    incomplete = [
        RetrievedChunk(
            chunk_id="",
            text="Some text",
            document_name="hr_policy.txt",
            document_type="HR",
            source_file="hr_policy.txt",
            page_number=None,
            section="General",
            distance=0.2,
            similarity_score=0.8,
        ),
        RetrievedChunk(
            chunk_id="chunk_001",
            text="Some text",
            document_name="",
            document_type="HR",
            source_file="",
            page_number=None,
            section="General",
            distance=0.2,
            similarity_score=0.8,
        ),
    ]
    assert build_citations(incomplete) == []
    assert format_citations([]) == "No verified policy sources available."
