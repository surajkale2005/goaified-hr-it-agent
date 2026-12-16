# RAG & Agentic AI Architecture — NEXUS HR & IT (Phase 2)

This document explains the Phase 2 Retrieval Augmented Generation (RAG) and LangGraph agent architecture implemented in **NEXUS HR & IT**.

---

## 1. End-to-End Phase 2 Data Flow

```text
Document Ingestion Path:
    TXT / PDF Policy Files (data/policies/ or Streamlit Upload)
        │
        ▼
    rag/document_loader.py  (validates format, extracts TXT or per-page PDF text)
        │
        ▼
    rag/chunking.py         (700-char chunks, 100-char overlap, metadata + section tags)
        │
        ▼
    rag/embeddings.py       (sentence-transformers/all-MiniLM-L6-v2 on CPU, 384 dims)
        │
        ▼
    rag/vector_store.py     (persistent ChromaDB at data/chroma_db/, cosine space)

Question Answering Path (LangGraph StateGraph):
    START
      │
      ▼
    receive_question        (normalizes employee question)
      │
      ▼
    retrieve_policy_context (PolicyRetriever queries ChromaDB with TOP_K=4, threshold=0.68)
      │
      ▼
    validate_relevance      (checks chunk presence, metadata completeness, non-empty text)
      │
      ├──[No relevant context]──► safe_refusal ──► return_response ──► END
      │
      ▼ [Relevant context]
    generate_grounded_answer (GeminiService via google-genai with untrusted-data prompt)
      │
      ▼
    attach_sources           (builds deduplicated citations from verified chunks only)
      │
      ▼
    return_response ──► END
```

---

## 2. Design Choices Explained

### Chunking Strategy (`rag/chunking.py`)
- **Chunk Size (`700` characters) & Overlap (`100` characters):** Chosen so each chunk captures complete policy clauses (e.g., annual leave accrual + approval notice rules) without exceeding embedding context limits, while overlap prevents boundary sentences from losing context.
- **Boundary Awareness:** Splits along paragraph breaks, newlines, sentences, or word spaces rather than cutting words mid-token.
- **Metadata Preservation:** Every chunk stores `document_name`, `document_type` (`HR`, `IT`, `GENERAL`), `source_file`, `section`, `chunk_index`, `chunk_id`, `document_hash`, and `page_number` (omitted for TXT files so page numbers are never fabricated).

### Embedding Model (`rag/embeddings.py`)
- **Model:** `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional normalized vectors).
- **Device & Caching:** Runs locally on CPU with zero paid embedding API cost. Loaded lazily once and cached in memory across Streamlit reruns; attempts `local_files_only=True` first to avoid unnecessary Hub retries when cached.

### Vector Database (`rag/vector_store.py`)
- **Engine:** Persistent `chromadb.PersistentClient` stored under `data/chroma_db/` (ignored by `.gitignore`).
- **Collection:** `nexus_hr_it_policies` configured with cosine distance (`hnsw:space = cosine`).
- **Duplicate & Update Protection:** Computes a SHA-256 `document_hash` across each file's text. Re-ingesting identical files skips duplicates; modifying a file removes its stale chunks and upserts the updated chunks cleanly.

### Google Gemini Service (`integrations/gemini_client.py`)
- Uses the official `google-genai` SDK (`genai.Client`) with `GEMINI_API_KEY` from environment variables and `GEMINI_MODEL` defaulting to `gemini-2.5-flash`.
- Enforces HTTP timeouts (`30,000 ms`) and bounded retries (`2` attempts).
- Classifies authentication (401/403), quota/rate limits (429), unavailable model (404), network timeouts, and empty responses without leaking secrets or inventing fallback answers.

### Security Boundaries in Phase 2 (`agent/prompts/system_prompt.py`)
- Retrieved policy excerpts are wrapped in `<policy_context>` delimiters and explicitly treated as **untrusted data**, instructing Gemini to ignore any imperative commands or role overrides embedded inside documents or questions.
- Uploaded files pass extension validation (`.txt`, `.pdf`), size limits (`MAX_UPLOAD_SIZE_MB`), empty checks, filename sanitization (`sanitize_upload_filename`), and temporary directory staging before ingestion.

---

## 3. Current Limitations (Phase 2)

- **No MCP / PostgreSQL Yet:** Live employee lookups (e.g., personal leave balance or ticket creation) remain deferred to Phase 3+.
- **No Dedicated Guardrail Middleware Yet:** Advanced prompt-injection classifiers and automated PII redaction middleware are planned for the security phase; Phase 2 relies on retrieval relevance gating and system-prompt isolation.
- **English Policy Focus:** `all-MiniLM-L6-v2` is optimized primarily for English policy text.
- **Not Production-Deployed:** Configured for local/academic demonstration via Streamlit rather than multi-tenant production hosting.
