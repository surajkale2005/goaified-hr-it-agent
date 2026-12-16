# RAG Retrieval Calibration & Evaluation — NEXUS HR & IT

This document records the empirical retrieval calibration performed for **Phase 2** using `sentence-transformers/all-MiniLM-L6-v2` (normalized embeddings) and ChromaDB (`hnsw:space = cosine`) over the demonstration policy files (`data/policies/hr_policy.txt` and `data/policies/it_policy.txt`).

---

## 1. Empirical Distance Calibration

Cosine distance in ChromaDB equals $1 - \text{cosine\_similarity}$ (lower distance = stronger semantic match).

Measured top retrieved chunks across real HR, IT, and unrelated queries (`chunk_size=700`, `chunk_overlap=100`, `TOP_K=4`):

| Query | Category | Top Matched Section | Measured Cosine Distance |
| :--- | :--- | :--- | :--- |
| How many days of sick leave do employees get? | HR | `hr_policy.txt` — `2. SICK LEAVE` | `0.2114` |
| How many annual leave days are employees allowed? | HR | `hr_policy.txt` — `1. ANNUAL LEAVE POLICY` | `0.3050` |
| What happens if a corporate laptop is lost or stolen? | IT | `it_policy.txt` — `2. LAPTOP ALLOCATION & HARDWARE LIFECYCLE` | `0.3623` |
| Can employees work from home? | HR | `hr_policy.txt` — `3. WORK FROM HOME (HYBRID & REMOTE WORK)` | `0.4358` |
| What is the minimum password length required? | IT | `it_policy.txt` — `1. PASSWORD & AUTHENTICATION SECURITY` | `0.4580` |
| What is the stock price of Apple today? | Unrelated | `it_policy.txt` — `2. LAPTOP ALLOCATION` (best noise match) | `0.8139` |
| Who won the 2022 FIFA World Cup? | Unrelated | `it_policy.txt` — `5. DATA SECURITY` (best noise match) | `0.8929` |
| Give me a recipe for chocolate chip cookies. | Unrelated | `it_policy.txt` — `1. PASSWORD SECURITY` (best noise match) | `0.9153` |

---

## 2. Selected Threshold & Rationale

- **Configured Threshold (`RAG_MAX_DISTANCE`):** `0.68`
- **Configured `TOP_K`:** `4`

Why `0.68`:
1. Every genuine HR and IT policy match scored between `0.2114` and `0.4580`, leaving generous headroom for paraphrased employee questions.
2. Noisy cross-topic chunks (for example `it_policy.txt` chunks scoring `0.7126+` on `"Can employees work from home?"`) are filtered out before reaching the LLM.
3. All tested unrelated questions scored `0.8139+`, so they are blocked at `validate_relevance` and routed directly to `safe_refusal` without calling Gemini.

---

## 3. Automated Test Verification

- **Unit Tests (Deterministic Fake Embeddings + Mocked Gemini):** Verify chunking, overlap, PDF page extraction, duplicate skipping, metadata filtering, citation formatting, safe refusal, and Gemini error mapping without requiring network access or paid API quotas.
- **Integration Tests (`@pytest.mark.integration`):** Verify real `sentence-transformers/all-MiniLM-L6-v2` 384-d embeddings, ChromaDB disk persistence across instances, accurate HR/IT retrieval, and unrelated query rejection.
