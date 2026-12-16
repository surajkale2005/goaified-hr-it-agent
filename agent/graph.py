"""LangGraph StateGraph orchestration for the NEXUS HR & IT policy agent."""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from agent.nodes.generate_answer import (
    attach_sources_node,
    make_generate_answer_node,
    return_response_node,
)
from agent.nodes.retrieve import make_retrieve_node, receive_question_node
from agent.nodes.validate_context import safe_refusal_node, validate_relevance_node
from agent.state import HelpdeskAgentState
from integrations.gemini_client import LLMClientProtocol
from rag.retriever import PolicyRetriever


def _route_after_validation(state: HelpdeskAgentState) -> str:
    """Route to grounded generation when validated context exists, else safe refusal."""
    if state.get("status") == "validated" and state.get("validated_context"):
        return "generate_grounded_answer"
    return "safe_refusal"


def build_helpdesk_graph(
    *,
    retriever: PolicyRetriever,
    llm_client: LLMClientProtocol,
) -> Any:
    """Compile and return the Phase 2 LangGraph policy helpdesk workflow."""
    graph = StateGraph(HelpdeskAgentState)

    graph.add_node("receive_question", receive_question_node)
    graph.add_node("retrieve_policy_context", make_retrieve_node(retriever))
    graph.add_node("validate_relevance", validate_relevance_node)
    graph.add_node("safe_refusal", safe_refusal_node)
    graph.add_node("generate_grounded_answer", make_generate_answer_node(llm_client))
    graph.add_node("attach_sources", attach_sources_node)
    graph.add_node("return_response", return_response_node)

    graph.add_edge(START, "receive_question")
    graph.add_edge("receive_question", "retrieve_policy_context")
    graph.add_edge("retrieve_policy_context", "validate_relevance")
    graph.add_conditional_edges(
        "validate_relevance",
        _route_after_validation,
        {
            "generate_grounded_answer": "generate_grounded_answer",
            "safe_refusal": "safe_refusal",
        },
    )
    graph.add_edge("generate_grounded_answer", "attach_sources")
    graph.add_edge("attach_sources", "return_response")
    graph.add_edge("safe_refusal", "return_response")
    graph.add_edge("return_response", END)

    return graph.compile()


def run_helpdesk_agent(
    question: str,
    *,
    retriever: PolicyRetriever,
    llm_client: LLMClientProtocol,
    document_type_filter: str | None = None,
) -> HelpdeskAgentState:
    """Execute one full LangGraph RAG cycle for an employee question."""
    compiled = build_helpdesk_graph(retriever=retriever, llm_client=llm_client)
    initial_state: HelpdeskAgentState = {
        "user_question": question,
        "document_type_filter": document_type_filter,
    }
    return compiled.invoke(initial_state)
