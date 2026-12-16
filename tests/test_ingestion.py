"""Tests for TXT/PDF loading, chunking, overlap, duplicate checks, and uploads."""

from __future__ import annotations

import io
import math
from pathlib import Path

import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from rag.chunking import chunk_pages, chunk_text
from rag.document_loader import DocumentLoadError, load_document
from rag.ingestion import ingest_directory, ingest_document, ingest_uploaded_bytes
from rag.vector_store import PolicyVectorStore


class _DeterministicEmbedder:
    """Fast deterministic 8-dimensional unit-vector embedder for unit tests."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            lowered = text.lower()
            raw = [
                float(lowered.count("leave") + lowered.count("annual") + 1),
                float(lowered.count("sick") + lowered.count("medical") + 1),
                float(lowered.count("password") + lowered.count("mfa") + 1),
                float(lowered.count("laptop") + lowered.count("hardware") + 1),
                float(lowered.count("vpn") + lowered.count("remote") + 1),
                float(lowered.count("onboarding") + 1),
                float(len(lowered) % 7 + 1),
                1.0,
            ]
            norm = math.sqrt(sum(v * v for v in raw))
            vectors.append([v / norm for v in raw])
        return vectors


def _build_pdf_bytes(pages_text: list[str]) -> bytes:
    """Build a valid multi-page PDF with extractable text using pypdf."""
    writer = PdfWriter()
    for text in pages_text:
        page = writer.add_blank_page(width=612, height=792)
        font_dict = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        font_ref = writer._add_object(font_dict)
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
        )
        safe = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 72 720 Td ({safe}) Tj ET".encode("latin-1"))
        page[NameObject("/Contents")] = writer._add_object(stream)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def test_load_txt_document_preserves_metadata(tmp_path: Path) -> None:
    """TXT document loads cleanly with preserved filename and None page_number."""
    txt_file = tmp_path / "hr_leave_guide.txt"
    txt_file.write_text("1. ANNUAL LEAVE\nEmployees receive 20 leave days.", encoding="utf-8")

    pages = load_document(txt_file)
    assert len(pages) == 1
    assert pages[0].document_name == "hr_leave_guide.txt"
    assert pages[0].document_type == "HR"
    assert pages[0].page_number is None
    assert "20 leave days" in pages[0].text


def test_load_pdf_document_extracts_page_numbers(tmp_path: Path) -> None:
    """PDF document extracts page-level text and 1-based page numbers."""
    pdf_file = tmp_path / "it_handbook.pdf"
    pdf_file.write_bytes(
        _build_pdf_bytes(
            [
                "1. PASSWORD SECURITY Minimum 14 characters required.",
                "2. LAPTOP ALLOCATION Laptops refresh every 36 months.",
            ]
        )
    )

    pages = load_document(pdf_file)
    assert len(pages) == 2
    assert pages[0].document_name == "it_handbook.pdf"
    assert pages[0].document_type == "IT"
    assert pages[0].page_number == 1
    assert pages[1].page_number == 2
    assert "14 characters" in pages[0].text
    assert "36 months" in pages[1].text


def test_empty_and_corrupted_and_unsupported_documents_fail_cleanly(tmp_path: Path) -> None:
    """Empty TXT, empty/corrupted PDF, and unsupported extensions raise DocumentLoadError."""
    empty_txt = tmp_path / "empty.txt"
    empty_txt.write_text("   \n\t ", encoding="utf-8")
    with pytest.raises(DocumentLoadError, match="empty"):
        load_document(empty_txt)

    corrupt_pdf = tmp_path / "broken.pdf"
    corrupt_pdf.write_bytes(b"not-a-valid-pdf-stream")
    with pytest.raises(DocumentLoadError, match="Failed to parse PDF"):
        load_document(corrupt_pdf)

    unsupported = tmp_path / "notes.docx"
    unsupported.write_text("content", encoding="utf-8")
    with pytest.raises(DocumentLoadError, match="Unsupported file format"):
        load_document(unsupported)


def test_chunk_text_generates_overlapping_chunks() -> None:
    """chunk_text splits long text within size limit and preserves overlap."""
    sentences = [f"Policy rule sentence number {idx:02d} applies to all staff." for idx in range(30)]
    long_text = " ".join(sentences)

    chunks = chunk_text(long_text, chunk_size=220, chunk_overlap=50)
    assert len(chunks) > 2
    assert all(len(c) <= 220 for c in chunks)

    # Verify consecutive chunks share overlapping content.
    overlap_window = chunks[0][-40:].strip()
    assert any(word in chunks[1] for word in overlap_window.split() if len(word) > 3)


def test_chunk_pages_retains_required_metadata(tmp_path: Path) -> None:
    """Every DocumentChunk retains document_name, type, source_file, page_number, chunk_id."""
    pdf_file = tmp_path / "hr_benefits.pdf"
    pdf_file.write_bytes(_build_pdf_bytes(["1. ANNUAL LEAVE POLICY\nEmployees get 20 days."]))
    pages = load_document(pdf_file, source_file="data/policies/hr_benefits.pdf")

    chunks = chunk_pages(pages, chunk_size=700, chunk_overlap=100)
    assert len(chunks) == 1
    meta = chunks[0].to_metadata()
    assert meta["document_name"] == "hr_benefits.pdf"
    assert meta["document_type"] == "HR"
    assert meta["source_file"] == "data/policies/hr_benefits.pdf"
    assert meta["page_number"] == 1
    assert str(meta["chunk_id"]).startswith("hr_benefits_pdf_p1_")


def test_duplicate_ingestion_is_skipped_and_updates_replace_old_chunks(tmp_path: Path) -> None:
    """Ingesting an unchanged file skips duplicates; modified content updates cleanly."""
    policy_dir = tmp_path / "policies"
    policy_dir.mkdir()
    hr_file = policy_dir / "hr_policy.txt"
    hr_file.write_text("1. ANNUAL LEAVE\nEmployees receive 20 leave days.", encoding="utf-8")

    store = PolicyVectorStore(tmp_path / "chroma_db")
    embedder = _DeterministicEmbedder()

    first = ingest_directory(policy_dir, vector_store=store, embedder=embedder)
    assert len(first) == 1
    assert first[0].status == "ingested"
    count_after_first = store.count()
    assert count_after_first == first[0].chunks_created

    duplicate = ingest_document(hr_file, vector_store=store, embedder=embedder)
    assert duplicate.status == "skipped_duplicate"
    assert store.count() == count_after_first

    hr_file.write_text("1. ANNUAL LEAVE\nEmployees receive 22 leave days.", encoding="utf-8")
    updated = ingest_document(hr_file, vector_store=store, embedder=embedder)
    assert updated.status == "updated"
    assert store.count() == updated.chunks_created


def test_upload_validation_and_safe_ingestion(tmp_path: Path) -> None:
    """Uploaded bytes validate extension, size, empty files, and path traversal safely."""
    store = PolicyVectorStore(tmp_path / "chroma_db")
    embedder = _DeterministicEmbedder()

    bad_ext = ingest_uploaded_bytes(
        raw_filename="../../evil.exe",
        file_bytes=b"binary",
        vector_store=store,
        embedder=embedder,
    )
    assert bad_ext.status == "failed"
    assert "Unsupported file type" in bad_ext.message

    empty_upload = ingest_uploaded_bytes(
        raw_filename="empty_policy.txt",
        file_bytes=b"",
        vector_store=store,
        embedder=embedder,
    )
    assert empty_upload.status == "failed"
    assert "empty" in empty_upload.message.lower()

    too_large = ingest_uploaded_bytes(
        raw_filename="huge.txt",
        file_bytes=b"a" * 2048,
        vector_store=store,
        embedder=embedder,
        max_size_bytes=1024,
    )
    assert too_large.status == "failed"
    assert "size limit" in too_large.message

    valid_pdf = ingest_uploaded_bytes(
        raw_filename="../../subdir/hr_onboarding_extra.pdf",
        file_bytes=_build_pdf_bytes(["1. ONBOARDING\nNew hires receive equipment on Day 1."]),
        vector_store=store,
        embedder=embedder,
    )
    assert valid_pdf.status == "ingested"
    assert valid_pdf.document_name == "hr_onboarding_extra.pdf"
    assert store.count() >= 1
