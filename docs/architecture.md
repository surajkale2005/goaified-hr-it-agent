# Architecture Overview — NEXUS HR & IT

This document describes the modular architecture of **NEXUS HR & IT** as established in **Phase 1** and how upcoming phases will integrate into the existing package layout.

---

## 1. Design Principles

- **Separation of Concerns:** UI rendering (`frontend/`), configuration (`config/`), diagnostics (`api/`), and future AI/data layers (`agent/`, `rag/`, `mcp_server/`, `database/`, `security/`, `voice/`) live in dedicated packages.
- **Fail-Safe Startup:** Missing `.env` files or unset optional keys never crash the UI. Non-strict settings loading falls back to safe defaults and surfaces actionable warnings in both the UI and health report.
- **Explicit Readiness Transparency:** Unimplemented features are clearly labeled *"Coming in future phases"* and reported as `Not Configured` or `Planned` by `api/health.py`.
- **Zero Hardcoded Secrets:** Credentials are never committed or embedded in source files.

---

## 2. Phase 1 Active Components

### `app.py` (Application Entry Point)
- Configures Streamlit page settings (`NEXUS HR & IT`, wide layout).
- Injects enterprise CSS via `frontend/styles.py`.
- Loads settings via `config/settings.py` (`load_settings(strict=False)`).
- Initializes logging via `config/logging_config.py`.
- Runs `api.health.run_health_check(settings)` and routes to the selected view in `frontend/views.py`.

### `config/settings.py` & `config/logging_config.py`
- Uses `python-dotenv` to load `.env` if present.
- Validates `APP_ENV` and `LOG_LEVEL` against allowed sets and raises `ConfigurationError` on invalid values (or missing required variables when `strict=True`).
- Configures idempotent console logging safe for Streamlit script reruns.

### `api/health.py`
- Evaluates core application readiness (`Configuration Manager`, `Policy Knowledge Assets`, `Frontend Dashboard`) and reports status for future-phase subsystems (`LangGraph`, `ChromaDB`, `PostgreSQL & MCP`, `Security Guardrails`, `Voice`).
- Exposes a structured `HealthReport` dataclass with `.to_dict()` serialization.

### `frontend/`
- `styles.py`: Dark navy / white SaaS theme with blue and violet accents.
- `components/sidebar.py`: Navigation menu across the 7 dashboard sections.
- `components/ui_cards.py`: Reusable metric cards, status badges, future-phase banners, and read-only policy viewer.
- `views.py`: Section renderers for `Overview`, `AI Helpdesk`, `HR Policies`, `IT Support`, `Employee Services`, `Voice Assistant`, and `System Status`.

### `data/policies/`
- `hr_policy.txt` and `it_policy.txt`: Fictional demonstration policy documents ready for Phase 1 inspection and Phase 3 RAG ingestion.

---

## 3. Target End-to-End Flow (Phases 2–6)

When all phases are complete, an employee query will traverse the following pipeline:

```text
Employee Input (Text or Voice STT)
    │
    ▼
[Phase 5: security/] Topic Filter -> Prompt Injection Check -> PII Redaction
    │
    ▼
[Phase 2: agent/] LangGraph StateGraph Router
    ├──► Policy Question ──► [Phase 3: rag/] ChromaDB Vector Search
    └──► Action / Lookup ──► [Phase 4: mcp_server/ -> database/] PostgreSQL Tools
    │
    ▼
Grounded Response -> [Phase 6: voice/] Optional TTS -> Streamlit UI
```
