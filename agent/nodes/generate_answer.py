"""LangGraph nodes for grounded LLM synthesis and traceable source attachment."""

from __future__ import annotations

import logging
from typing import Callable

from agent.nodes.validate_context import SAFE_REFUSAL_MESSAGE
from agent.prompts.system_prompt import (
    INSUFFICIENT_EVIDENCE_TOKEN,
    SYSTEM_PROMPT,
    build_grounded_user_prompt,
)
from agent.state import HelpdeskAgentState
from integrations.gemini_client import LLMClientProtocol, LLMServiceError
from rag.citations import build_citations

logger = logging.getLogger("nexus.agent.nodes.generate_answer")


def make_generate_answer_node(
    llm_client: LLMClientProtocol,
) -> Callable[[HelpdeskAgentState], HelpdeskAgentState]:
    """Create the LangGraph generation node bound to a Gemini/LLM client."""

    def generate_grounded_answer(state: HelpdeskAgentState) -> HelpdeskAgentState:
        validated_chunks = list(state.get("validated_context") or [])
        question = str(state.get("user_question") or "").strip()

        if not validated_chunks or not question:
            return {
                "answer": SAFE_REFUSAL_MESSAGE,
                "citations": [],
                "status": "refused",
            }

        user_prompt = build_grounded_user_prompt(question, validated_chunks)

        try:
            raw_answer = llm_client.generate_answer(
                system_prompt=SYSTEM_PROMPT,
                user_prompt=user_prompt,
            )
        except LLMServiceError as exc:
            logger.warning("LLM generation failed safely: %s", exc)
            return {
                "answer": "",
                "citations": [],
                "status": "error",
                "error_message": str(exc),
            }
        except Exception as exc:
            logger.exception("Unexpected error during LLM generation.")
            return {
                "answer": "",
                "citations": [],
                "status": "error",
                "error_message": f"Unexpected response generation error: {exc}",
            }

        cleaned = raw_answer.strip()
        if not cleaned or INSUFFICIENT_EVIDENCE_TOKEN in cleaned:
            logger.info("LLM reported insufficient policy evidence for question.")
            return {
                "answer": SAFE_REFUSAL_MESSAGE,
                "citations": [],
                "status": "refused",
                "refusal_reason": "Retrieved policy chunks did not answer this specific question.",
            }

        return {
            "answer": cleaned,
            "status": "answered",
            "error_message": None,
        }

    return generate_grounded_answer


def attach_sources_node(state: HelpdeskAgentState) -> HelpdeskAgentState:
    """Attach verified citations strictly from validated context chunks."""
    if state.get("status") != "answered":
        return {"citations": []}

    validated_chunks = list(state.get("validated_context") or [])
    citations = build_citations(validated_chunks)
    if not citations:
        logger.warning("Answer lacked valid traceable citations; refusing safely.")
        return {
            "answer": SAFE_REFUSAL_MESSAGE,
            "citations": [],
            "status": "refused",
        }

    return {"citations": citations}


def return_response_node(state: HelpdeskAgentState) -> HelpdeskAgentState:
    """Terminal LangGraph node preserving the finalized response state."""
    return {}
