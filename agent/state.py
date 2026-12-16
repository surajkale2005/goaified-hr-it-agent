"""Typed LangGraph agent state definitions for NEXUS HR & IT."""

from __future__ import annotations

from typing import Literal, TypedDict

from rag.citations import SourceCitation
from rag.retriever import RetrievedChunk

AgentRunStatus = Literal[
    "pending",
    "retrieved",
    "validated",
    "answered",
    "refused",
    "error",
]


class HelpdeskAgentState(TypedDict, total=False):
    """State passed between nodes in the NEXUS HR & IT LangGraph workflow."""

    user_question: str
    document_type_filter: str | None
    retrieved_documents: list[RetrievedChunk]
    validated_context: list[RetrievedChunk]
    answer: str
    citations: list[SourceCitation]
    status: AgentRunStatus
    error_message: str | None
    collection_empty: bool
    refusal_reason: str | None
