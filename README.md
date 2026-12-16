# NEXUS HR & IT — Intelligent Enterprise Helpdesk AI Agent

<p align="center">

**An AI-powered employee support platform for intelligent HR and IT assistance.**

Built with Python 3.11, LangGraph, Google Gemini, ChromaDB, Sentence Transformers, and Streamlit.

**Project Status:** Phase 2 — RAG + Agentic AI Intelligence Engine

</p>

---

## Overview

**NEXUS HR & IT** is an intelligent enterprise helpdesk platform designed to simplify employee support through grounded AI assistance.

Phase 1 established the modular project architecture, centralized configuration, logging, health diagnostics, and enterprise Streamlit dashboard. **Phase 2** adds the complete Retrieval Augmented Generation (RAG) pipeline and LangGraph agent workflow so employees can query verified HR and IT policy documents with traceable source citations.

> **Scope Notice:** PostgreSQL employee lookups via MCP, dedicated PII redaction/guardrail middleware, voice I/O, and Docker Compose deployment remain planned for subsequent phases and are not yet active.

---

## Problem Statement

Employees frequently depend on HR and IT teams for repetitive policy questions, including:
- Annual leave, sick leave, and hybrid work rules.
- Onboarding timelines and attendance expectations.
- Password/MFA standards, laptop allocation, software access, and IT support SLAs.

NEXUS reduces manual support friction by retrieving verified policy excerpts from ChromaDB and synthesizing concise, source-cited answers with LangGraph and Google Gemini—while refusing out-of-scope or unsupported questions instead of hallucinating.

---

## Technology Stack

| Layer | Technology | Status |
|---|---|---|
| Language | Python 3.11 | Active (Phase 1+) |
| Frontend | Streamlit | Active (Phase 1+) |
| Configuration & Logging | `python-dotenv`, Python `logging` | Active (Phase 1+) |
| Document Loaders | `pypdf`, UTF-8 TXT loader | Active (Phase 2) |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (CPU) | Active (Phase 2) |
| Vector Database | ChromaDB (`data/chroma_db/`, cosine space) | Active (Phase 2) |
| Agent Orchestration | LangGraph (`StateGraph`) | Active (Phase 2) |
| LLM | Google Gemini (`google-genai`, default `gemini-2.5-flash`) | Active (Phase 2) |
| Testing | Pytest | Active (Phase 1+) |
| Database & MCP | PostgreSQL + MCP Server | Planned (Future Phases) |
| Security Middleware | Prompt Injection & PII Redaction | Planned (Future Phases) |
| Voice & Containers | Whisper / TTS & Docker Compose | Planned (Future Phases) |

---

## Phase 2 Architecture

```text
Employee Question (Streamlit AI Helpdesk)
    │
    ▼
LangGraph StateGraph (agent/graph.py)
    ├──► receive_question
    ├──► retrieve_policy_context ──► PolicyRetriever (rag/retriever.py)
    │                                   └──► ChromaDB + all-MiniLM-L6-v2
    ├──► validate_relevance
    │       ├──[No relevant chunks]──► safe_refusal ──► END
    │       └──[Relevant chunks]─────► generate_grounded_answer (GeminiService)
    │                                      └──► attach_sources (rag/citations.py) ──► END
```

Detailed documentation:
- [docs/architecture.md](docs/architecture.md) — Core Phase 1 platform foundation
- [docs/rag_architecture.md](docs/rag_architecture.md) — Phase 2 RAG, chunking, ChromaDB, Gemini, and LangGraph design
- [docs/rag_evaluation.md](docs/rag_evaluation.md) — Empirical cosine distance calibration and test strategy
- [docs/setup.md](docs/setup.md) — Beginner-friendly installation guide

---

## Project Structure

```text
goaified-hr-it-agent/
├── app.py                      # Streamlit entry point
├── requirements.txt            # Phase 1 + Phase 2 dependencies
├── pyproject.toml              # Package metadata, pytest & ruff config
├── .env.example                # Environment template (no real secrets)
├── .gitignore                  # Ignores .env*, .venv, chroma_db, caches
├── LICENSE                     # MIT License
├── README.md
├── config/
│   ├── settings.py             # Centralized env settings & validation
│   └── logging_config.py       # Standardized logging setup
├── api/
│   └── health.py               # Application & subsystem health checks
├── rag/
│   ├── document_loader.py      # TXT & PDF (pypdf) document extraction
│   ├── chunking.py             # Overlapping chunking (700/100) + metadata
│   ├── embeddings.py           # Cached CPU SentenceTransformer wrapper
│   ├── vector_store.py         # Persistent ChromaDB wrapper
│   ├── ingestion.py            # Batch, single-file & safe upload ingestion
│   ├── retriever.py            # Semantic retrieval + distance threshold
│   └── citations.py            # Traceable non-fabricated source citations
├── integrations/
│   └── gemini_client.py        # google-genai SDK wrapper + error handling
├── agent/
│   ├── state.py                # Typed HelpdeskAgentState
│   ├── graph.py                # Compiled LangGraph StateGraph
│   ├── prompts/system_prompt.py
│   └── nodes/
│       ├── retrieve.py
│       ├── validate_context.py
│       └── generate_answer.py
├── frontend/
│   ├── styles.py
│   ├── views.py                # Interactive AI Helpdesk + dashboard views
│   └── components/
├── data/
│   ├── policies/               # Fictional HR & IT demonstration policies
│   └── chroma_db/              # Persistent ChromaDB storage (git-ignored)
├── mcp_server/, database/, security/, voice/  # Planned future phases
├── tests/                      # Automated Phase 1 & Phase 2 pytest suites
└── docs/
```

---

## Installation & Environment Setup

### 1. Create and activate a Python 3.11 virtual environment
```bash
python3.11 -m venv .venv
source .venv/bin/activate   # macOS / Linux
# .venv\Scripts\activate    # Windows PowerShell
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure environment variables
```bash
cp .env.example .env
```

Edit `.env` and add your Google Gemini API key (optional for unit tests, required for live LLM answer generation):
```ini
GEMINI_API_KEY="your-gemini-api-key"
GEMINI_MODEL="gemini-2.5-flash"
```

Key Phase 2 settings in `.env.example`:
- `EMBEDDING_MODEL="sentence-transformers/all-MiniLM-L6-v2"`
- `CHROMA_PERSIST_DIR="./data/chroma_db"`
- `CHROMA_COLLECTION="nexus_hr_it_policies"`
- `CHUNK_SIZE="700"`
- `CHUNK_OVERLAP="100"`
- `RAG_TOP_K="4"`
- `RAG_MAX_DISTANCE="0.68"`
- `MAX_UPLOAD_SIZE_MB="5"`

---

## How to Run

### Start the Streamlit Application
```bash
streamlit run app.py
```
1. Open the **AI Helpdesk** tab in the sidebar.
2. Click **Index Sample Policies** (or upload a `.txt` / `.pdf` policy file).
3. Ask HR or IT policy questions and inspect the grounded answer and **Verified Sources** expander.

### Run Automated Tests
Run all unit and local integration tests:
```bash
python -m pytest -v
```

Run fast unit tests only (excluding real SentenceTransformers integration tests):
```bash
python -m pytest -v -m "not integration"
```

---

## Current Limitations

- **MCP & PostgreSQL Not Implemented:** Employee-specific database lookups and ticket creation are deferred to future phases.
- **No Dedicated Guardrail/PII Middleware Yet:** Automated PII redaction and standalone prompt-injection classifiers will be added in the security phase.
- **Demonstration Data Only:** Sample policies in `data/policies/` are fictional demonstration data, and this repository is not configured for production deployment.

---

## License

MIT License — see [LICENSE](LICENSE).
