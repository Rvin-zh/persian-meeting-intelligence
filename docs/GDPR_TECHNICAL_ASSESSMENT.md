# GDPR-Informed Technical Assessment — Privacy-Aware Persian Meeting Intelligence

> **Important Scope Disclaimer:** This document is a **GDPR-informed technical architecture assessment** created as part of an independent research extension in trustworthy AI engineering. It is **not** a legal opinion, regulatory certification, or formal legal GDPR compliance attestation. Production deployment requires institutional legal review, Data Processing Agreements (DPAs), and organizational governance controls.

---

## 1. Purpose & System Scope

**Persian Meeting Intelligence** ingests code-switched Persian–English engineering meeting transcripts, indexes chunks into an embedded local **ChromaDB** vector store, persists relational records in **SQLite** (`data/meetings.db`), performs question answering via **Pydantic AI** agents backed by Google Gemini, and optionally dispatches action items to **Jira**.

Processing raw meeting transcripts introduces direct confidentiality and personal-data risks when names, phone numbers, national IDs, email addresses, financial identifiers, street addresses, or API credentials are transmitted to external LLM or issue-tracking APIs. This assessment maps the implemented technical safeguards (`backend/services/privacy.py`, `backend/services/accountability.py`, `backend/services/database.py`) to core principles in Regulation (EU) 2016/679 (GDPR).

---

## 2. Article-by-Article Technical Mapping

| GDPR Provision | Principle | Implemented Architectural Safeguard | Verification Artifact | Remaining Gaps for Full Organizational Readiness |
| :--- | :--- | :--- | :--- | :--- |
| **Article 5(1)(c)** | **Data Minimisation** | `backend/services/privacy.py` (`protect_text`, `mode="hybrid"`) strips and pseudonymises `PERSON`, `PHONE`, `EMAIL`, `NATIONAL_ID`, `IBAN`, `CARD`, `ADDRESS`, `IP_ADDRESS`, and `API_KEY` into deterministic tokens (`<PERSON_1>`, `<PHONE_1>`, ...) **before** external LLM calls (`ingest_meeting` and `ask_meeting`), reducing prompt token exposure by `13.35%` (`232.9 -> 201.8` tokens). | `test_privacy_e2e.py::test_ingest_and_rag_protect_llm_prompts_e2e` | Audio binary sent directly to `transcribe_audio` still reaches Gemini when ASR is invoked; local Whisper/on-prem ASR would eliminate raw audio transfer. |
| **Article 5(1)(e)** | **Storage Limitation** | Privacy reports (`privacy_audit_json`) store entity counts, spans, and mode telemetry while `PseudonymVault` operates as an ephemeral per-session memory object rather than permanently persisting re-identification lookup tables across sessions. | `backend/services/privacy.py` (`PseudonymVault`) | Automated TTL-based retention purging on `meetings` and `jira_approval_queue` is scoped as a straightforward future background job. |
| **Article 17** | **Right to Erasure ("Right to be Forgotten")** | `DELETE /api/meetings/{meeting_id}` (`backend/main.py`) performs coordinated deletion across **both** relational storage (`meeting_store.delete` covering `meetings` and `meetings_fts` index) and dense vector embeddings (`vector_store.delete_meeting` in ChromaDB). | `backend/tests/test_api.py::test_delete_meeting` | Cascading purge of historical `jira_approval_queue` rows referencing a deleted `meeting_id` and backup pruning should be added if cross-table erasure audits are required. |
| **Article 25** | **Data Protection by Design and by Default** | The RAG endpoint (`AskRequest.privacy_mode`) defaults to `"hybrid"` (reversible pseudonymisation + contextual false-positive filtering), and outbound Jira auditing (`audit_jira_tasks`) defaults `requires_human_approval = True` when `contains_pii`, unmapped assignee, or low evidence confidence (`< 0.60`) is detected. | `backend/models/schemas.py`, `backend/services/accountability.py` | Setting `privacy_mode="hybrid"` as default on `CreateMeetingRequest` for new deployments (currently kept at `"baseline"` to preserve B.Sc. regression fixture backwards-compatibility). |
| **Article 32** | **Security of Processing** | SQLite schema `SCHEMA_VERSION = 4` records per-meeting `privacy_audit_json` and structured `jira_approval_queue` states (`pending`/`approved`/`rejected`) alongside `detect_pii_leakage` post-generation checks. Localhost-only CORS bounds are enforced in `backend/main.py`. | `backend/services/database.py`, `backend/tests/test_accountability_e2e.py` | Full at-rest encryption (SQLCipher / OS KMS disk encryption) and per-meeting RBAC/authentication tokens remain unimplemented in this local prototype. |
| **Article 35** | **Data Protection Impact Assessment (DPIA) Risk Framing** | Documented below as a structured threat model evaluating systematic monitoring of workplace speech, external LLM data egress, and automated ticketing consequences. | Section 3 of this document | Mandatory formal DPIA sign-off by a Data Protection Officer (DPO) prior to processing real employee recordings. |

---

## 3. Risk Assessment & Human Oversight Controls (DPIA-Aligned Summary)

Processing spoken employee interactions involves high inherent risk because transcripts combine behavioral observations, performance evaluations, and incidental personal disclosures (`Art. 35(3)` considerations when systematically evaluating natural persons):

1. **Risk 1 — Unintended PII Egress to External LLM APIs:**
   - *Technical Mitigation:* Pre-call hybrid Persian–English recogniser supporting both Persian (`۰-۹`) and ASCII digits, Iranian Code Melli mod-11 validation (`is_valid_iran_national_id`), false-positive preservation of Jira/HTTP identifiers (`KAN-104`, `401`, `280ms`), and reversible session pseudonymisation.
   - *Observed Benchmark Impact:* Eliminates sensitive identifier leakage from `0.722` (privacy–utility benchmark) / `0.867` (RAGAS/DeepEval baseline) down to **`0.000`** in `hybrid` mode.
2. **Risk 2 — Hallucinated Claims in Sensitive Organizational Decisions:**
   - *Technical Mitigation:* `verify_rag_answer()` computes bilingual lexical + character 3-gram grounding against retrieved chunks (`confidence`, `unsupported_claim_rate`) and activates explicit Persian abstention warnings (`abstained=True`) when evidence falls below `0.40`.
3. **Risk 3 — Automated External Ticketing Exposure (Jira Side-Effects):**
   - *Technical Mitigation:* `audit_jira_tasks()` + SQLite `ApprovalStore` gates uncertain or PII-containing extracted tasks (`require_approval=True` or via `POST /api/meetings/{id}/jira/verify` and `/jira/approvals`), recording reviewer identity, timestamp, and decision rationale before dispatch.
