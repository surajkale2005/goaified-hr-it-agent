"""Google Gemini LLM integration using the official google-genai SDK."""

from __future__ import annotations

import logging
import os
from typing import Any, Protocol

from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types

logger = logging.getLogger("nexus.integrations.gemini")

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
DEFAULT_TIMEOUT_MS = 30_000
DEFAULT_MAX_RETRIES = 2


class LLMServiceError(RuntimeError):
    """Raised when the Gemini API fails, is unconfigured, or returns empty output."""

    def __init__(self, message: str, *, error_code: str = "llm_error") -> None:
        super().__init__(message)
        self.error_code = error_code


class LLMClientProtocol(Protocol):
    """Protocol implemented by GeminiService and deterministic test mocks."""

    def generate_answer(self, *, system_prompt: str, user_prompt: str) -> str:
        """Generate a grounded text response from a system and user prompt."""


def _sanitize_secret(text: str, secret: str) -> str:
    """Redact any accidental API key occurrence from exception messages."""
    if secret and secret in text:
        return text.replace(secret, "[REDACTED]")
    return text


def _classify_api_error(exc: genai_errors.APIError, api_key: str) -> LLMServiceError:
    """Map Google Gen AI APIError status codes and details to safe messages."""
    code = getattr(exc, "code", None)
    status = str(getattr(exc, "status", "") or "").upper()
    raw_msg = _sanitize_secret(str(exc), api_key)
    lowered = raw_msg.lower()

    if code in {401, 403} or "api_key_invalid" in lowered or "api key not valid" in lowered:
        return LLMServiceError(
            "Gemini API authentication failed. Verify that GEMINI_API_KEY in .env is valid.",
            error_code="invalid_api_key",
        )
    if code == 429 or "resource_exhausted" in status or "quota" in lowered or "rate" in lowered:
        return LLMServiceError(
            "Gemini API rate limit or quota exceeded. Please wait and try again shortly.",
            error_code="rate_limit_or_quota",
        )
    if code == 404 or "not_found" in status or "not found" in lowered:
        return LLMServiceError(
            "Configured Gemini model is unavailable for this API key. Check GEMINI_MODEL.",
            error_code="model_unavailable",
        )
    if code == 400:
        return LLMServiceError(
            f"Gemini rejected the request ({status or 'BAD_REQUEST'}). Check model and configuration.",
            error_code="bad_request",
        )
    if code in {408, 500, 502, 503, 504}:
        return LLMServiceError(
            f"Gemini service is temporarily unavailable (HTTP {code}). Please retry.",
            error_code="service_unavailable",
        )
    return LLMServiceError(
        f"Gemini API request failed (HTTP {code or 'unknown'}). Please retry later.",
        error_code="api_error",
    )


class GeminiService:
    """Safe wrapper around ``google.genai.Client`` with timeouts, retries, and error handling."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = DEFAULT_GEMINI_MODEL,
        timeout_ms: int = DEFAULT_TIMEOUT_MS,
        max_retries: int = DEFAULT_MAX_RETRIES,
        client: Any = None,
    ) -> None:
        resolved_key = (
            api_key if api_key is not None else os.environ.get("GEMINI_API_KEY", "")
        ).strip()
        self._api_key = resolved_key
        self.model = model.strip() or DEFAULT_GEMINI_MODEL
        self.timeout_ms = max(1_000, timeout_ms)
        self.max_retries = max(1, max_retries)
        self._client = client

    def _get_client(self) -> Any:
        """Return or initialize the underlying ``google.genai.Client``."""
        if self._client is not None:
            return self._client
        if not self._api_key:
            raise LLMServiceError(
                "GEMINI_API_KEY is not configured. Add GEMINI_API_KEY to your .env file.",
                error_code="missing_api_key",
            )

        http_options = genai_types.HttpOptions(
            timeout=self.timeout_ms,
            retry_options=genai_types.HttpRetryOptions(
                attempts=self.max_retries,
                initial_delay=1.0,
                max_delay=4.0,
            ),
        )
        self._client = genai.Client(
            api_key=self._api_key,
            http_options=http_options,
        )
        return self._client

    def generate_answer(self, *, system_prompt: str, user_prompt: str) -> str:
        """Generate a grounded answer from Gemini without fabricating fallback answers."""
        if not user_prompt.strip():
            raise LLMServiceError(
                "Cannot generate an answer for an empty prompt.",
                error_code="empty_prompt",
            )

        client = self._get_client()
        config = genai_types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0.1,
            max_output_tokens=700,
        )

        try:
            response = client.models.generate_content(
                model=self.model,
                contents=user_prompt,
                config=config,
            )
        except genai_errors.APIError as exc:
            classified = _classify_api_error(exc, self._api_key)
            logger.warning("Gemini API error (%s): %s", classified.error_code, classified)
            raise classified from exc
        except (TimeoutError, ConnectionError, OSError) as exc:
            safe_err = _sanitize_secret(str(exc), self._api_key)
            logger.warning("Gemini network/timeout failure: %s", safe_err)
            raise LLMServiceError(
                "Network or timeout error while contacting Gemini API. Check connectivity and retry.",
                error_code="network_error",
            ) from exc
        except Exception as exc:
            safe_err = _sanitize_secret(str(exc), self._api_key)
            logger.warning("Unexpected Gemini SDK failure: %s", safe_err)
            raise LLMServiceError(
                "Unexpected error while communicating with Gemini API.",
                error_code="unexpected_error",
            ) from exc

        text = getattr(response, "text", None)
        cleaned = text.strip() if isinstance(text, str) else ""
        if not cleaned:
            logger.warning("Gemini returned an empty response for model '%s'.", self.model)
            raise LLMServiceError(
                "Gemini returned an empty response. Unable to generate a policy answer.",
                error_code="empty_response",
            )

        return cleaned
