"""LangGraph node for validating retrieved context and safe refusal handling."""

from __future__ import annotations

import logging
import re

from agent.state import HelpdeskAgentState
from rag.retriever import RetrievedChunk

logger = logging.getLogger("nexus.agent.nodes.validate_context")

_WORD_RE = re.compile(r"[a-z0-9]{3,}")

SAFE_REFUSAL_MESSAGE = (
    "I can only answer HR and IT policy questions supported by the indexed company "
    "policy documents. I could not find sufficient verified policy evidence to answer "
    "this request."
)

EMPTY_DB_MESSAGE = (
    "The policy knowledge base has not been initialized yet. Please index or upload "
    "HR and IT policy documents in the Document Knowledge Base panel first."
)


def _has_usable_evidence(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
    """Filter out blank or metadata-incomplete chunks before LLM synthesis."""
    usable: list[RetrievedChunk] = []
    for chunk in chunks:
        if not chunk.text.strip():
            continue
        if not chunk.document_name.strip() or not chunk.chunk_id.strip():
            continue
        if len(_WORD_RE.findall(chunk.text.lower())) < 3:
            continue
        usable.append(chunk)
    return usable


def validate_relevance_node(state: HelpdeskAgentState) -> HelpdeskAgentState:
    """Validate that retrieved chunks are present and usable before generation."""
    if state.get("status") in {"error", "refused"}:
        return {}

    retrieved = list(state.get("retrieved_documents") or [])
    usable = _has_usable_evidence(retrieved)

    if not usable:
        logger.info("Validation failed: no usable policy chunks retrieved.")
        return {
            "validated_context": [],
            "status": "refused",
            "refusal_reason": state.get("refusal_reason")
            or (
                EMPTY_DB_MESSAGE
                if state.get("collection_empty")
                else SAFE_REFUSAL_MESSAGE
            ),
        }

    return {
        "validated_context": usable,
        "status": "validated",
    }


def safe_refusal_node(state: HelpdeskAgentState) -> HelpdeskAgentState:
    """Return a non-fabricated refusal when evidence is missing or out-of-scope."""
    if state.get("status") == "error":
        return {
            "answer": "",
            "citations": [],
        }

    reason = state.get("refusal_reason")
    if state.get("collection_empty"):
        message = EMPTY_DB_MESSAGE
    elif reason and reason.strip():
        message = reason.strip()
        if message != SAFE_REFUSAL_MESSAGE and "Please enter" not in message:
            message = f"{SAFE_REFUSAL_MESSAGE}\n\nDetails: {message}"
    else:
        message = SAFE_REFUSAL_MESSAGE

    return {
        "answer": message,
        "citations": [],
        "status": "refused",
    }
