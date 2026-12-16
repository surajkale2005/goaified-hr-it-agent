"""LangGraph node for receiving questions and retrieving policy chunks."""

from __future__ import annotations

import logging
from typing import Callable

from agent.state import HelpdeskAgentState
from rag.retriever import PolicyRetriever

logger = logging.getLogger("nexus.agent.nodes.retrieve")


def receive_question_node(state: HelpdeskAgentState) -> HelpdeskAgentState:
    """Normalize the incoming employee question and initialize state fields."""
    question = str(state.get("user_question") or "").strip()
    if not question:
        return {
            "user_question": "",
            "retrieved_documents": [],
            "validated_context": [],
            "citations": [],
            "status": "refused",
            "refusal_reason": "Please enter an HR or IT policy question.",
            "error_message": None,
        }

    return {
        "user_question": question,
        "retrieved_documents": [],
        "validated_context": [],
        "answer": "",
        "citations": [],
        "status": "pending",
        "error_message": None,
        "collection_empty": False,
        "refusal_reason": None,
    }


def make_retrieve_node(
    retriever: PolicyRetriever,
) -> Callable[[HelpdeskAgentState], HelpdeskAgentState]:
    """Create the LangGraph retrieval node bound to a ``PolicyRetriever``."""

    def retrieve_policy_context(state: HelpdeskAgentState) -> HelpdeskAgentState:
        if state.get("status") == "refused":
            return {}

        question = str(state.get("user_question") or "").strip()
        doc_filter = state.get("document_type_filter")

        try:
            result = retriever.retrieve(
                question,
                document_type=doc_filter,
            )
        except Exception as exc:
            logger.exception("Policy retrieval failed unexpectedly.")
            return {
                "retrieved_documents": [],
                "validated_context": [],
                "status": "error",
                "error_message": f"Policy retrieval error: {exc}",
            }

        return {
            "retrieved_documents": list(result.chunks),
            "collection_empty": result.collection_empty,
            "status": "retrieved",
            "refusal_reason": None if result.has_results else result.message,
        }

    return retrieve_policy_context
