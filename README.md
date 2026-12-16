# NEXUS HR & IT — Intelligent Employee Support Platform

**Tagline:** *Intelligent Employee Support, Powered by AI.*  
**Assignment:** GoAified AI Agent Engineer Internship  
**Current Stage:** **Phase 1 — Project Foundation, Configuration, Frontend Shell & Health Diagnostics**

---

## Project Overview

**NEXUS HR & IT** is a modular, production-style HR & IT Helpdesk AI Agent platform designed to unify internal policy guidance, IT support triage, and employee self-service under a single enterprise dashboard.

In **Phase 1**, this repository delivers the foundational Python architecture, centralized environment and logging management, an enterprise Streamlit dashboard (`NEXUS HR & IT`), application health diagnostics, fictional demonstration policy documents, and automated `pytest` tests.

> **Important Scope Notice:** AI orchestration (LangGraph), vector search (ChromaDB RAG), database tools (PostgreSQL + MCP), security guardrails (prompt injection & PII redaction), voice I/O, and Docker Compose are **not implemented yet**. They are scheduled for Phases 2–6 and are explicitly marked as *"Coming in future phases"* across the UI and documentation.

---

## Problem Statement

Growing organizations struggle with fragmented internal support:
- HR policies (leave, remote work, onboarding) and IT procedures (password resets, hardware provisioning, access approvals) live in static, hard-to-search documents.
- Support teams repeatedly answer routine questions instead of handling complex escalations.
- Naive AI chatbots risk leaking sensitive employee PII, hallucinating company rules, or falling victim to prompt injection attacks.

---

## Key Objectives

1. **Modular Enterprise Architecture:** Separate UI, configuration, orchestration, retrieval, database/MCP, security, voice, and API layers cleanly.
2. **Reliable Foundation First (Phase 1):** Ensure clean Python 3.11 packaging, strict secret hygiene, graceful configuration handling, and automated health checks before adding AI complexity.
3. **Production-Ready Roadmap (Phases 2–6):** Incrementally integrate LangGraph orchestration, ChromaDB RAG, PostgreSQL via MCP, AI security guardrails, voice I/O, and Docker Compose.

---

## Technology Stack

### Active in Phase 1
- **Language:** Python 3.11
- **Frontend UI:** Streamlit (`>=1.39.0`)
- **Configuration:** `python-dotenv` + typed dataclasses (`config/settings.py`)
- **Logging:** Python standard `logging` (`config/logging_config.py`)
- **Testing:** `pytest`

### Planned for Future Phases (Not Installed / Not Active Yet)
- **Agent Orchestration:** LangGraph & LLM providers (Phase 2)
- **RAG & Vector Store:** ChromaDB (Phase 3)
- **Employee Data & Tools:** PostgreSQL via Model Context Protocol (MCP) (Phase 4)
- **Security Guardrails:** Prompt injection detection, PII redaction, HR/IT topic restrictions (Phase 5)
- **Voice & Containerization:** Speech-to-Text / Text-to-Speech & Docker Compose (Phase 6)

---

## Architecture

Phase 1 establishes clean package boundaries so future capabilities plug in without refactoring the core application:

```text
User Browser
    │
    ▼
Streamlit Frontend (app.py -> frontend/views.py, frontend/components/)
    │
    ├──► Config & Logging (config/settings.py, config/logging_config.py)
    ├──► Health Diagnostics (api/health.py)
    └──► Sample Policy Assets (data/policies/hr_policy.txt, it_policy.txt)

Future Phases (Scaffolded Packages):
    ├──► agent/          (Phase 2: LangGraph nodes & prompts)
    ├──► rag/            (Phase 3: ChromaDB ingestion & retrieval)
    ├──► database/       (Phase 4: PostgreSQL models & connection)
    ├──► mcp_server/     (Phase 4: MCP tools for HR/IT actions)
    ├──► security/       (Phase 5: Prompt injection, PII redaction, topic guard)
    └──► voice/          (Phase 6: STT & TTS audio pipeline)
```

See [docs/architecture.md](docs/architecture.md) for a detailed architectural breakdown.

---

## Project Structure

```text
goaified-hr-it-agent/
├── app.py                      # Streamlit entry point
├── requirements.txt            # Phase 1 Python dependencies
├── pyproject.toml              # Project metadata, pytest, and lint config
├── .env.example                # Environment variable template (no real secrets)
├── .gitignore                  # Ignores .env, .venv, caches, and local DBs
├── LICENSE                     # MIT License
├── README.md                   # Project documentation
├── config/
│   ├── settings.py             # Centralized settings & env validation
│   └── logging_config.py       # Standardized application logging
├── api/
│   └── health.py               # Application & subsystem health checks
├── frontend/
│   ├── styles.py               # Dark navy / white enterprise CSS theme
│   ├── views.py                # 7 dashboard section views
│   ├── components/
│   │   ├── sidebar.py          # Navigation sidebar component
│   │   └── ui_cards.py         # Reusable cards, badges, banners, policy viewer
│   └── assets/                 # Static frontend assets (placeholder)
├── agent/                      # Future Phase 2: LangGraph nodes & prompts
│   ├── nodes/
│   └── prompts/
├── rag/                        # Future Phase 3: ChromaDB RAG pipeline
├── mcp_server/                 # Future Phase 4: MCP server & tools
│   └── tools/
├── database/                   # Future Phase 4: PostgreSQL persistence
├── security/                   # Future Phase 5: Guardrails & PII redaction
├── voice/                      # Future Phase 6: Voice I/O pipeline
├── integrations/               # Future external service connectors
├── data/
│   ├── policies/
│   │   ├── hr_policy.txt       # Fictional HR demonstration policy
│   │   └── it_policy.txt       # Fictional IT demonstration policy
│   └── sample_employees/       # Future Phase 4 employee seed data
├── tests/                      # Automated pytest suite
├── docs/
│   ├── architecture.md         # Detailed architecture documentation
│   ├── setup.md                # Beginner-friendly setup guide
│   └── screenshots/            # UI screenshot directory
├── scripts/                    # Future ingestion & utility scripts
└── .github/workflows/          # Future CI/CD pipelines
```

---

## Installation Instructions

### Prerequisites
- **Python 3.11**
- **Git**

### 1. Clone and enter the repository
```bash
git clone <your-repository-url>
cd goaified-hr-it-agent
```

### 2. Create and activate a Python 3.11 virtual environment
```bash
python3.11 -m venv .venv
source .venv/bin/activate   # macOS / Linux
# .venv\Scripts\activate    # Windows PowerShell
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

---

## Environment Setup

Copy `.env.example` to `.env`:
```bash
cp .env.example .env
```

> **Note:** Phase 1 does **not** require an LLM API key, PostgreSQL database, or ChromaDB instance. Even if `.env` is missing, the app starts gracefully using safe fallback defaults and displays a clear configuration notice in the UI.

See [docs/setup.md](docs/setup.md) for a complete walkthrough.

---

## How to Run

### Run the Streamlit Application
```bash
streamlit run app.py
```
Then open the local URL printed in your terminal (typically `http://localhost:8501`).

### Run the Test Suite
```bash
pytest
```

---

## Current Implementation Status

| Feature / Subsystem | Status | Phase |
| :--- | :--- | :--- |
| Modular Project Structure | **Completed** | Phase 1 |
| Centralized Config & `.env` Validation | **Completed** | Phase 1 |
| Structured Python Logging | **Completed** | Phase 1 |
| Enterprise Streamlit UI (`NEXUS HR & IT`) | **Completed** | Phase 1 |
| Application Health & Readiness Check | **Completed** | Phase 1 |
| Fictional HR & IT Sample Policies | **Completed** | Phase 1 |
| Phase 1 `pytest` Suite | **Completed** | Phase 1 |
| LangGraph Agent Orchestration | Planned | Phase 2 |
| ChromaDB RAG Policy Search | Planned | Phase 3 |
| PostgreSQL + MCP Integration | Planned | Phase 4 |
| Prompt Injection, PII Redaction & Topic Guard | Planned | Phase 5 |
| Voice Input/Output & Docker Compose | Planned | Phase 6 |

---

## Development Roadmap

1. **Phase 1 (Current):** Architecture, configuration, logging, health checks, enterprise UI shell, sample policy data, documentation, and foundational tests.
2. **Phase 2:** LangGraph stateful agent workflow, intent routing, and LLM integration.
3. **Phase 3:** ChromaDB vector indexing and grounded RAG retrieval over HR/IT policies.
4. **Phase 4:** PostgreSQL schema and MCP server tools for employee records and IT tickets.
5. **Phase 5:** Security middleware (prompt injection defense, PII redaction, topic restrictions).
6. **Phase 6:** Voice I/O (STT/TTS), Docker Compose orchestration, CI workflows, and end-to-end integration tests.

---

## Security Considerations

- **No Hardcoded Secrets:** All credentials are read exclusively from environment variables via `python-dotenv`.
- **`.env` Protection:** `.env` is listed in `.gitignore` so local secrets are never committed.
- **Safe Status Reporting:** Health checks report only whether optional keys are configured (`bool`), never exposing raw secret values in logs or UI output.
- **Future Guardrails:** Prompt injection filtering, PII redaction, and strict HR/IT topic enforcement will sit in `security/` before any LLM or MCP call in Phase 5.

---

## Future Improvements

- Multi-turn conversational memory persisted per session
- Role-based access control (RBAC) for HR administrators vs. general employees
- Automated CI pipeline in `.github/workflows/` running `pytest`, linting, and secret scanning
- Containerized multi-service deployment (`app`, `postgres`, `mcp_server`) via Docker Compose

---

## License

This project is licensed under the [MIT License](LICENSE).
