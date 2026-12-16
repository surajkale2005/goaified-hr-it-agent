"""Document loading utilities for TXT and PDF policy files."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pypdf import PdfReader
from pypdf.errors import PdfReadError

logger = logging.getLogger("nexus.rag.document_loader")

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".txt", ".pdf"})
DocumentCategory = Literal["HR", "IT", "GENERAL"]


class DocumentLoadError(ValueError):
    """Raised when a policy document cannot be validated or extracted."""


@dataclass(frozen=True)
class LoadedDocumentPage:
    """Represents extracted text and preserved metadata for one file or PDF page."""

    text: str
    document_name: str
    document_type: DocumentCategory
    source_file: str
    page_number: int | None = None


def infer_document_type(
    document_name: str,
    explicit_type: str | None = None,
) -> DocumentCategory:
    """Infer or validate document category (HR, IT, or GENERAL)."""
    if explicit_type:
        normalized = explicit_type.strip().upper()
        if normalized in {"HR", "IT", "GENERAL"}:
            return normalized  # type: ignore[return-value]
        raise DocumentLoadError(
            f"Unsupported document_type '{explicit_type}'. Expected HR, IT, or GENERAL."
        )

    lowered = document_name.lower()
    if "hr" in lowered or "human_resource" in lowered or "leave" in lowered:
        return "HR"
    if "it" in lowered or "security" in lowered or "laptop" in lowered or "tech" in lowered:
        return "IT"
    return "GENERAL"


def validate_supported_file(file_path: Path) -> str:
    """Validate that the path exists, is a regular file, and has a supported extension."""
    if not file_path.exists() or not file_path.is_file():
        raise DocumentLoadError(f"Policy file does not exist: '{file_path}'.")

    ext = file_path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise DocumentLoadError(
            f"Unsupported file format '{ext or '<none>'}' for '{file_path.name}'. "
            f"Supported formats: {supported}."
        )
    return ext


def _load_txt(
    file_path: Path,
    *,
    doc_name: str,
    doc_type: DocumentCategory,
    source_file: str,
) -> list[LoadedDocumentPage]:
    """Read and validate a plain-text policy document."""
    try:
        raw_text = file_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise DocumentLoadError(
            f"Failed to read TXT document '{doc_name}': {exc}"
        ) from exc

    cleaned = raw_text.strip()
    if not cleaned:
        raise DocumentLoadError(f"TXT document '{doc_name}' is empty.")

    logger.info("Loaded TXT document '%s' (%d characters).", doc_name, len(cleaned))
    return [
        LoadedDocumentPage(
            text=cleaned,
            document_name=doc_name,
            document_type=doc_type,
            source_file=source_file,
            page_number=None,
        )
    ]


def _load_pdf(
    file_path: Path,
    *,
    doc_name: str,
    doc_type: DocumentCategory,
    source_file: str,
) -> list[LoadedDocumentPage]:
    """Read and extract per-page text from a PDF document using pypdf."""
    try:
        reader = PdfReader(str(file_path))
    except (PdfReadError, OSError, ValueError, Exception) as exc:
        raise DocumentLoadError(
            f"Failed to parse PDF document '{doc_name}': {exc}"
        ) from exc

    pages: list[LoadedDocumentPage] = []
    try:
        total_pages = len(reader.pages)
        for index, page in enumerate(reader.pages):
            extracted = (page.extract_text() or "").strip()
            if extracted:
                pages.append(
                    LoadedDocumentPage(
                        text=extracted,
                        document_name=doc_name,
                        document_type=doc_type,
                        source_file=source_file,
                        page_number=index + 1,
                    )
                )
    except (PdfReadError, OSError, ValueError, Exception) as exc:
        raise DocumentLoadError(
            f"Failed while extracting pages from PDF '{doc_name}': {exc}"
        ) from exc

    if not pages:
        raise DocumentLoadError(
            f"PDF document '{doc_name}' ({total_pages} page(s)) contains no extractable text."
        )

    logger.info(
        "Loaded PDF document '%s' (%d/%d non-empty pages).",
        doc_name,
        len(pages),
        total_pages,
    )
    return pages


def load_document(
    file_path: Path | str,
    *,
    document_name: str | None = None,
    document_type: str | None = None,
    source_file: str | None = None,
) -> list[LoadedDocumentPage]:
    """Load a TXT or PDF policy document and preserve source metadata.

    Args:
        file_path: Path to the policy file on disk.
        document_name: Original filename to preserve (useful for uploaded temp files).
        document_type: Optional explicit category (``HR``, ``IT``, or ``GENERAL``).
        source_file: Optional source identifier string for citation metadata.

    Returns:
        List of ``LoadedDocumentPage`` objects (1 item for TXT, 1 per non-empty PDF page).

    Raises:
        DocumentLoadError: If the file is missing, unsupported, empty, or corrupted.
    """
    path = Path(file_path)
    ext = validate_supported_file(path)

    resolved_name = (document_name or path.name).strip()
    if not resolved_name:
        raise DocumentLoadError("Document name cannot be empty.")

    resolved_type = infer_document_type(resolved_name, document_type)
    resolved_source = source_file or resolved_name

    if ext == ".txt":
        return _load_txt(
            path,
            doc_name=resolved_name,
            doc_type=resolved_type,
            source_file=resolved_source,
        )
    return _load_pdf(
        path,
        doc_name=resolved_name,
        doc_type=resolved_type,
        source_file=resolved_source,
    )
