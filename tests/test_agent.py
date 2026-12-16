"""Tests for the LangGraph RAG agent and Gemini API error handling."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest
from google.genai import errors as genai_errors

from agent.graph import run_helpdesk_agent
from agent.prompts.system_prompt import INSUFFICIENT_EVIDENCE_TOKEN
from integrations.gemini_client import GeminiService, LLMServiceError
from rag.chunking import DocumentChunk
from rag.retriever import PolicyRetriever
from rag.vector_store import PolicyVectorStore


class _KeywordEmbedder:
    """Deterministic unit-vector embedder separating HR, IT, and unrelated queries."""

    @staticmethod
    def _vec(text: str) -> list[float]:
        lowered = text.lower()
        if "leave" in lowered or "sick" in lowered or "annual" in lowered:
            raw = [1.0, 0.0, 0.0]
        elif "password" in lowered or "mfa" in lowered or "laptop" in lowered:
            raw = [0.0, 1.0, 0.0]
        else:
            raw = [0.0, 0.0, 1.0]
        norm = math.sqrt(sum(x * x for x in raw))
        return [x / norm for x in raw]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


class _MockLLM:
    """Mock LLM returning a predetermined grounded answer or refusal token."""

    def __init__(self, response: str | Exception) -> None:
        self.response = response
        self.calls: list[tuple[str, str]] = []

    def generate_answer(self, *, system_prompt: str, user_prompt: str) -> str:
        self.calls.append((system_prompt, user_prompt))
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


def _build_seeded_retriever(tmp_path: Path) -> PolicyRetriever:
    embedder = _KeywordEmbedder()
    store = PolicyVectorStore(tmp_path / "chroma_db")
    chunks = [
        DocumentChunk(
            chunk_id="hr_policy_txt_0000",
            text="Full-time employees accrue 20 paid annual leave days per calendar year.",
            document_name="hr_policy.txt",
            document_type="HR",
            source_file="data/policies/hr_policy.txt",
            page_number=None,
            section="1. ANNUAL LEAVE POLICY",
            chunk_index=0,
            document_hash="hr_hash",
        ),
        DocumentChunk(
            chunk_id="it_policy_txt_0000",
            text="All corporate accounts must use a minimum 14-character passphrase with MFA.",
            document_name="it_policy.txt",
            document_type="IT",
            source_file="data/policies/it_policy.txt",
            page_number=None,
            section="1. PASSWORD & AUTHENTICATION SECURITY",
            chunk_index=0,
            document_hash="it_hash",
        ),
    ]
    store.upsert_chunks(chunks, embedder.embed_documents([c.text for c in chunks]))
    return PolicyRetriever(store, embedder, top_k=4, max_distance=0.4)


def test_agent_answers_grounded_hr_question_with_citations(tmp_path: Path) -> None:
    """LangGraph workflow retrieves HR policy, generates answer, and attaches citations."""
    retriever = _build_seeded_retriever(tmp_path)
    mock_llm = _MockLLM("Full-time employees accrue 20 paid annual leave days per year [1].")

    result = run_helpdesk_agent(
        "How many annual leave days are allowed?",
        retriever=retriever,
        llm_client=mock_llm,
    )

    assert result["status"] == "answered"
    assert "20 paid annual leave days" in result["answer"]
    assert len(result["citations"]) == 1
    assert result["citations"][0].document_name == "hr_policy.txt"
    assert result["citations"][0].chunk_id == "hr_policy_txt_0000"
    assert "UNTRUSTED DATA" in mock_llm.calls[0][0]


def test_agent_refuses_unanswerable_or_out_of_scope_question(tmp_path: Path) -> None:
    """Out-of-scope questions are refused safely without invoking the LLM."""
    retriever = _build_seeded_retriever(tmp_path)
    mock_llm = _MockLLM("Should never be called.")

    result = run_helpdesk_agent(
        "Who won the 2022 World Cup?",
        retriever=retriever,
        llm_client=mock_llm,
    )

    assert result["status"] == "refused"
    assert result["citations"] == []
    assert "only answer HR and IT policy questions" in result["answer"]
    assert len(mock_llm.calls) == 0


def test_agent_refuses_when_llm_signals_insufficient_evidence(tmp_path: Path) -> None:
    """When retrieved chunks fail to answer the exact question, agent refuses cleanly."""
    retriever = _build_seeded_retriever(tmp_path)
    mock_llm = _MockLLM(INSUFFICIENT_EVIDENCE_TOKEN)

    result = run_helpdesk_agent(
        "What is the bereavement leave policy for extended cousins?",
        retriever=retriever,
        llm_client=mock_llm,
    )

    assert result["status"] == "refused"
    assert result["citations"] == []


def test_agent_handles_llm_error_without_fabricating_answer(tmp_path: Path) -> None:
    """LLMServiceError transitions LangGraph state to error with zero fake citations."""
    retriever = _build_seeded_retriever(tmp_path)
    mock_llm = _MockLLM(
        LLMServiceError("Gemini API rate limit exceeded.", error_code="rate_limit_or_quota")
    )

    result = run_helpdesk_agent(
        "What is the minimum password length?",
        retriever=retriever,
        llm_client=mock_llm,
    )

    assert result["status"] == "error"
    assert result["answer"] == ""
    assert result["citations"] == []
    assert "rate limit" in (result["error_message"] or "").lower()


def test_gemini_service_missing_key_raises_error() -> None:
    """GeminiService raises a clear LLMServiceError when GEMINI_API_KEY is missing."""
    service = GeminiService(api_key="")
    with pytest.raises(LLMServiceError, match="GEMINI_API_KEY is not configured"):
        service.generate_answer(system_prompt="sys", user_prompt="How many leave days?")


@pytest.mark.parametrize(
    ("code", "status", "expected_code"),
    [
        (401, "UNAUTHENTICATED", "invalid_api_key"),
        (429, "RESOURCE_EXHAUSTED", "rate_limit_or_quota"),
        (404, "NOT_FOUND", "model_unavailable"),
    ],
)
def test_gemini_service_maps_api_errors_without_leaking_key(
    code: int,
    status: str,
    expected_code: str,
) -> None:
    """API errors map cleanly and redact any API key echoed in underlying exceptions."""
    fake_secret = "AIzaSySecretKey1234567890"

    class _ErrorModels:
        def generate_content(self, **kwargs: Any) -> Any:
            del kwargs
            raise genai_errors.APIError(
                code,
                {"error": {"status": status, "message": f"Failed for {fake_secret}"}},
            )

    class _FakeClient:
        models = _ErrorModels()

    service = GeminiService(api_key=fake_secret, client=_FakeClient())
    with pytest.raises(LLMServiceError) as exc_info:
        service.generate_answer(system_prompt="sys", user_prompt="Question")

    assert exc_info.value.error_code == expected_code
    assert fake_secret not in str(exc_info.value)


def test_gemini_service_handles_network_error_and_empty_response() -> None:
    """Network timeouts and blank model outputs raise classified LLMServiceError."""

    class _TimeoutModels:
        def generate_content(self, **kwargs: Any) -> Any:
            del kwargs
            raise TimeoutError("Connection timed out")

    class _TimeoutClient:
        models = _TimeoutModels()

    timeout_service = GeminiService(api_key="test-key", client=_TimeoutClient())
    with pytest.raises(LLMServiceError, match="Network or timeout"):
        timeout_service.generate_answer(system_prompt="sys", user_prompt="Question")

    class _EmptyResponse:
        text = "   "

    class _EmptyModels:
        def generate_content(self, **kwargs: Any) -> Any:
            del kwargs
            return _EmptyResponse()

    class _EmptyClient:
        models = _EmptyModels()

    empty_service = GeminiService(api_key="test-key", client=_EmptyClient())
    with pytest.raises(LLMServiceError, match="empty response"):
        empty_service.generate_answer(system_prompt="sys", user_prompt="Question")
