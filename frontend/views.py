"""Dashboard section views for NEXUS HR & IT (Phase 1)."""

from __future__ import annotations

import streamlit as st

from agent.graph import run_helpdesk_agent
from api.health import HealthReport, run_health_check
from config.settings import Settings
from frontend.components.ui_cards import (
    render_future_phase_banner,
    render_metric_row,
    render_page_header,
    render_policy_viewer,
    render_status_card,
)
from integrations.gemini_client import GeminiService
from rag.citations import SourceCitation
from rag.embeddings import SentenceTransformerEmbedder, get_embedder
from rag.ingestion import ingest_directory, ingest_uploaded_bytes
from rag.retriever import PolicyRetriever
from rag.vector_store import PolicyVectorStore


@st.cache_resource(show_spinner=False)
def _get_cached_embedder(model_name: str) -> SentenceTransformerEmbedder:
    """Cache the local SentenceTransformer wrapper across Streamlit reruns."""
    return get_embedder(model_name=model_name, device="cpu")


def _render_config_warnings(settings: Settings) -> None:
    """Display graceful configuration notices when running with fallback defaults."""
    if settings.warnings:
        warning_lines = "\n".join(f"- {warning}" for warning in settings.warnings)
        st.warning(f"Configuration Notice (Non-Fatal):\n{warning_lines}")


def render_overview(settings: Settings, health: HealthReport) -> None:
    """Render the executive Overview section."""
    render_page_header(
        title=settings.app_name,
        subtitle=settings.app_tagline,
        badge_text=f"Phase 1 Foundation · v{settings.app_version}",
    )
    _render_config_warnings(settings)

    render_metric_row(
        [
            ("System Status", health.overall_status, f"Checked {health.checked_at_utc}"),
            (
                "Active Services",
                f"{health.operational_count} / {len(health.services)}",
                "Core Phase 1 modules operational",
            ),
            (
                "Future Modules",
                str(health.unconfigured_count),
                "Not configured in Phase 1",
            ),
            (
                "Environment",
                settings.app_env.capitalize(),
                f"Log level: {settings.log_level}",
            ),
        ]
    )

    st.markdown(
        '<div class="nexus-section-title">Platform Readiness Summary</div>',
        unsafe_allow_html=True,
    )
    cols = st.columns(2)
    for idx, service in enumerate(health.services):
        with cols[idx % 2]:
            render_status_card(
                title=service.name,
                category=service.category,
                status=service.status,
                phase=service.phase,
                details=service.details,
            )

    render_future_phase_banner(
        feature_name="End-to-End Agentic Workflows",
        target_phase="Phases 2 - 6",
        summary=(
            "Phase 1 establishes the modular repository, configuration layer, health diagnostics, "
            "enterprise UI shell, and demonstration policy documents. Autonomous AI reasoning, "
            "document retrieval, database tools, security guardrails, and voice capabilities are "
            "not active yet."
        ),
        planned_capabilities=[
            "Phase 2: LangGraph multi-step agent orchestration and LLM routing",
            "Phase 3: ChromaDB vector indexing and RAG policy retrieval",
            "Phase 4: PostgreSQL employee & ticket integration via MCP",
            "Phase 5: Prompt injection protection, PII redaction, and topic enforcement",
            "Phase 6: Voice input/output pipeline and Docker Compose deployment",
        ],
    )


def _render_citations_block(citations: list[SourceCitation]) -> None:
    """Display verified policy citations separately from the generated answer."""
    if not citations:
        return
    with st.expander(f"Verified Sources ({len(citations)})", expanded=True):
        for citation in citations:
            page_info = (
                f" · Page {citation.page_number}"
                if citation.page_number is not None
                else ""
            )
            st.markdown(
                f"**[{citation.index}] {citation.document_name}**{page_info}  \n"
                f"Section: `{citation.section}` · Chunk ID: `{citation.chunk_id}`"
            )


def render_ai_helpdesk(settings: Settings) -> None:
    """Render the interactive Phase 2 RAG + LangGraph AI Helpdesk section."""
    render_page_header(
        title="AI Helpdesk",
        subtitle="Ask HR or IT policy questions grounded in verified company documents.",
        badge_text=f"Phase 2 Active · {settings.gemini_model}",
    )

    vector_store = PolicyVectorStore(
        persist_dir=settings.resolved_chroma_dir,
        collection_name=settings.chroma_collection,
    )

    try:
        stats = vector_store.get_stats()
    except Exception as exc:
        st.error(f"Unable to access ChromaDB vector store: {exc}")
        return

    render_metric_row(
        [
            (
                "Vector Store",
                "Initialized" if stats.total_chunks > 0 else "Not Initialized",
                f"{stats.total_chunks} indexed chunk(s)",
            ),
            (
                "Indexed Documents",
                str(len(stats.document_names)),
                ", ".join(stats.document_names) if stats.document_names else "None indexed yet",
            ),
            (
                "Gemini LLM",
                "Configured" if settings.gemini_configured else "API Key Missing",
                f"Model: {settings.gemini_model}",
            ),
            (
                "Embedding Model",
                "all-MiniLM-L6-v2",
                f"Top-K: {settings.rag_top_k} · Max dist: {settings.rag_max_distance}",
            ),
        ]
    )

    if not settings.gemini_configured:
        st.warning(
            "GEMINI_API_KEY is not set. Add GEMINI_API_KEY to your .env file to enable "
            "live answer generation. You can still initialize and inspect the vector store below."
        )

    if stats.total_chunks == 0:
        st.info(
            "The ChromaDB policy knowledge base has not been initialized yet. "
            "Click 'Index Sample Policies' below or upload a TXT/PDF policy document."
        )

    with st.expander("Policy Knowledge Base & Document Upload", expanded=(stats.total_chunks == 0)):
        col_init, col_upload = st.columns([1, 2])

        with col_init:
            st.markdown("**Sample Policy Indexing**")
            st.caption(
                "Loads `hr_policy.txt` and `it_policy.txt` from `data/policies/` into ChromaDB."
            )
            if st.button("Index Sample Policies", type="secondary", use_container_width=True):
                with st.status("Indexing sample HR and IT policies...", expanded=True) as status_box:
                    try:
                        embedder = _get_cached_embedder(settings.embedding_model)
                        results = ingest_directory(
                            settings.policies_dir,
                            vector_store=vector_store,
                            embedder=embedder,
                            chunk_size=settings.chunk_size,
                            chunk_overlap=settings.chunk_overlap,
                        )
                        for res in results:
                            st.write(f"- {res.document_name}: {res.message}")
                        status_box.update(label="Sample policies processed.", state="complete")
                        st.rerun()
                    except Exception as exc:
                        status_box.update(label="Indexing failed.", state="error")
                        st.error(f"Failed to index sample policies: {exc}")

        with col_upload:
            st.markdown("**Upload Policy Document (TXT or PDF)**")
            upload_category = st.selectbox(
                "Document Category",
                options=["Auto-detect", "HR", "IT", "GENERAL"],
                key="helpdesk_upload_category",
            )
            uploaded_file = st.file_uploader(
                f"Select a .txt or .pdf file (max {settings.max_upload_size_mb} MB)",
                type=["txt", "pdf"],
                accept_multiple_files=False,
                key="helpdesk_policy_uploader",
            )
            if uploaded_file is not None and st.button(
                "Ingest Uploaded Policy", type="primary"
            ):
                with st.status(f"Ingesting '{uploaded_file.name}'...", expanded=True) as status_box:
                    try:
                        embedder = _get_cached_embedder(settings.embedding_model)
                        doc_type_arg = (
                            None if upload_category == "Auto-detect" else upload_category
                        )
                        result = ingest_uploaded_bytes(
                            raw_filename=uploaded_file.name,
                            file_bytes=uploaded_file.getvalue(),
                            vector_store=vector_store,
                            embedder=embedder,
                            max_size_bytes=settings.max_upload_size_mb * 1024 * 1024,
                            chunk_size=settings.chunk_size,
                            chunk_overlap=settings.chunk_overlap,
                            document_type=doc_type_arg,
                        )
                        if result.status == "failed":
                            status_box.update(label="Upload failed.", state="error")
                            st.error(result.message)
                        elif result.status == "skipped_duplicate":
                            status_box.update(label="Duplicate skipped.", state="complete")
                            st.info(result.message)
                        else:
                            status_box.update(label="Upload ingested.", state="complete")
                            st.success(result.message)
                    except Exception as exc:
                        status_box.update(label="Upload ingestion error.", state="error")
                        st.error(f"Unexpected error ingesting upload: {exc}")

    st.markdown(
        '<div class="nexus-section-title">Policy Assistant Conversation</div>',
        unsafe_allow_html=True,
    )

    if "helpdesk_history" not in st.session_state:
        st.session_state["helpdesk_history"] = []

    ctrl_col1, ctrl_col2 = st.columns([2, 1])
    with ctrl_col1:
        selected_category = st.selectbox(
            "Policy Scope Filter",
            options=["All Policies", "HR", "IT"],
            index=0,
            key="helpdesk_scope_filter",
        )
    with ctrl_col2:
        st.markdown("<div style='height: 1.75rem;'></div>", unsafe_allow_html=True)
        if st.button("Clear Chat", use_container_width=True):
            st.session_state["helpdesk_history"] = []
            st.rerun()

    for entry in st.session_state["helpdesk_history"]:
        with st.chat_message("user"):
            st.markdown(entry["question"])
        with st.chat_message("assistant"):
            status_label = entry.get("status", "answered")
            if status_label == "error":
                st.error(entry.get("error_message") or "An error occurred while generating the answer.")
            elif status_label == "refused":
                st.warning(entry["answer"])
            else:
                st.markdown(entry["answer"])
                _render_citations_block(entry.get("citations", []))

    question = st.chat_input("Ask an HR or IT policy question...")
    if question:
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.status("Running LangGraph RAG workflow...", expanded=False) as status_box:
                try:
                    embedder = _get_cached_embedder(settings.embedding_model)
                    retriever = PolicyRetriever(
                        vector_store=vector_store,
                        embedder=embedder,
                        top_k=settings.rag_top_k,
                        max_distance=settings.rag_max_distance,
                    )
                    llm_client = GeminiService(
                        api_key=settings.gemini_api_key,
                        model=settings.gemini_model,
                    )
                    scope_arg = (
                        None if selected_category == "All Policies" else selected_category
                    )
                    agent_result = run_helpdesk_agent(
                        question,
                        retriever=retriever,
                        llm_client=llm_client,
                        document_type_filter=scope_arg,
                    )
                    run_status = str(agent_result.get("status") or "error")
                    if run_status == "answered":
                        status_box.update(label="Answer grounded in policy sources.", state="complete")
                    elif run_status == "refused":
                        status_box.update(label="Insufficient policy evidence — safe refusal.", state="complete")
                    else:
                        status_box.update(label="Agent encountered an error.", state="error")
                except Exception as exc:
                    run_status = "error"
                    agent_result = {
                        "answer": "",
                        "citations": [],
                        "status": "error",
                        "error_message": f"Helpdesk execution error: {exc}",
                    }
                    status_box.update(label="Execution error.", state="error")

            if run_status == "error":
                err_text = str(
                    agent_result.get("error_message")
                    or "Unable to generate response due to an API or system error."
                )
                st.error(err_text)
            elif run_status == "refused":
                st.warning(str(agent_result.get("answer") or ""))
            else:
                st.markdown(str(agent_result.get("answer") or ""))
                _render_citations_block(list(agent_result.get("citations") or []))

        st.session_state["helpdesk_history"].append(
            {
                "question": question,
                "answer": str(agent_result.get("answer") or ""),
                "citations": list(agent_result.get("citations") or []),
                "status": run_status,
                "error_message": agent_result.get("error_message"),
            }
        )


def render_hr_policies(settings: Settings) -> None:
    """Render the HR Policies section with sample Phase 1 document preview."""
    render_page_header(
        title="HR Policies",
        subtitle="Centralized repository for leave, attendance, remote work, and onboarding guidelines.",
        badge_text="Sample Data Active · RAG Coming in Phase 3",
    )
    render_future_phase_banner(
        feature_name="Semantic Policy Search & RAG Q&A",
        target_phase="Phase 3",
        summary=(
            "ChromaDB embeddings and semantic retrieval are coming in future phases. "
            "In Phase 1, you can inspect the fictional demonstration HR policy document below."
        ),
        planned_capabilities=[
            "Document chunking and embedding ingestion into ChromaDB",
            "Cited policy snippet retrieval with section-level provenance",
            "Automated policy change re-indexing via scripts/",
        ],
    )
    render_policy_viewer(
        "Demonstration HR Policy Document",
        settings.hr_policy_path,
    )


def render_it_support(settings: Settings) -> None:
    """Render the IT Support section with sample Phase 1 document preview."""
    render_page_header(
        title="IT Support",
        subtitle="Hardware provisioning, access management, password standards, and security procedures.",
        badge_text="Sample Data Active · Automation Coming in Phase 3-4",
    )
    render_future_phase_banner(
        feature_name="Automated IT Troubleshooting & Ticket Triage",
        target_phase="Phase 3 & Phase 4",
        summary=(
            "Automated IT diagnostics, RAG-backed troubleshooting, and ticket creation are "
            "coming in future phases. Review the fictional demonstration IT policy below."
        ),
        planned_capabilities=[
            "RAG retrieval over IT security and device provisioning policies",
            "Guided hardware/software access request workflows",
            "Live IT ticket creation and status tracking via MCP tools",
        ],
    )
    render_policy_viewer(
        "Demonstration IT Policy Document",
        settings.it_policy_path,
    )


def render_employee_services(settings: Settings) -> None:
    """Render the Employee Services placeholder section."""
    render_page_header(
        title="Employee Services",
        subtitle="Self-service lookups for leave balances, assigned hardware, and open requests.",
        badge_text="Coming in future phases",
    )
    render_future_phase_banner(
        feature_name="PostgreSQL Integration via Model Context Protocol (MCP)",
        target_phase="Phase 4",
        summary=(
            "Direct employee record lookups and service mutations are coming in future phases. "
            "Database schemas and MCP tool endpoints are not active in Phase 1."
        ),
        planned_capabilities=[
            "Dedicated MCP server exposing typed HR and IT tools",
            "PostgreSQL persistence for employee profiles, leave balances, and IT tickets",
            "Role-scoped, audited read/write actions with PII protection",
        ],
    )
    render_status_card(
        title="PostgreSQL & MCP Server",
        category="Employee Data",
        status="Not Configured",
        phase="Phase 4",
        details=(
            "Connection string present in environment; integration starts in Phase 4."
            if settings.postgres_configured
            else "POSTGRES_DSN and MCP_SERVER_URL are not configured in Phase 1."
        ),
    )


def render_voice_assistant(settings: Settings) -> None:
    """Render the Voice Assistant placeholder section."""
    render_page_header(
        title="Voice Assistant",
        subtitle="Hands-free speech input and spoken helpdesk responses for employees.",
        badge_text="Coming in future phases",
    )
    render_future_phase_banner(
        feature_name="Voice Input & Output Pipeline",
        target_phase="Phase 6",
        summary=(
            "Audio capture, speech-to-text transcription, and text-to-speech synthesis are "
            "coming in future phases and are not active in Phase 1."
        ),
        planned_capabilities=[
            "Low-latency Speech-to-Text (STT) transcription for voice queries",
            "Natural Text-to-Speech (TTS) audio playback for helpdesk responses",
            "Unified security guardrails applied identically to voice transcripts",
        ],
    )
    render_status_card(
        title="Voice Assistant Pipeline",
        category="Multimodal",
        status="Not Configured",
        phase="Phase 6",
        details=(
            f"Provider set ({settings.voice_provider}); voice pipeline starts in Phase 6."
            if settings.voice_provider
            else "VOICE_PROVIDER is not configured in Phase 1."
        ),
    )


def render_system_status(settings: Settings, health: HealthReport) -> None:
    """Render live System Status, configuration diagnostics, and health check."""
    render_page_header(
        title="System Status",
        subtitle="Application health checks, configuration validation, and subsystem readiness.",
        badge_text=f"Overall: {health.overall_status}",
    )

    if st.button("Re-run Health Check", type="primary"):
        health = run_health_check(settings)

    _render_config_warnings(settings)

    render_metric_row(
        [
            ("Application", health.app_name, f"Version {health.app_version}"),
            ("Overall Health", health.overall_status, f"Checked {health.checked_at_utc}"),
            (
                ".env File",
                "Loaded" if settings.env_file_loaded else "Not Present",
                "Using defaults for unset vars",
            ),
            (
                "LLM API Keys",
                "Detected (Inactive)" if settings.llm_configured else "Not Configured",
                "Not required in Phase 1",
            ),
        ]
    )

    st.markdown(
        '<div class="nexus-section-title">Subsystem Diagnostics</div>',
        unsafe_allow_html=True,
    )
    for service in health.services:
        render_status_card(
            title=service.name,
            category=service.category,
            status=service.status,
            phase=service.phase,
            details=service.details,
        )

    with st.expander("Raw Health Check JSON Payload", expanded=False):
        st.json(health.to_dict())
