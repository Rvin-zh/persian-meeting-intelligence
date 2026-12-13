# Persian Meeting Intelligence

**End-of-Bachelor (B.Sc.) Final Project — Multimodal AI Meeting Assistant, Grounded RAG Pipeline & Acoustic Research**

> **Academic Supervision:** Supervised by [**Dr. Rojiar Pir Mohammadiani**](https://research.uok.ac.ir/~rpirmohammadiani/en/), Associate Professor, Department of IT and Computer Engineering, Faculty of Engineering, University of Kurdistan.  
> **Author:** Arvin Zaheri ([@Rvin-zh](https://github.com/Rvin-zh))  
> **Note:** This repository has been re-uploaded under this account due to issues with the previous GitHub account.

**[ English ]** · [[ فارسی (Persian) ]](README.fa.md)

---

## Abstract & Overview

**Persian Meeting Intelligence** is an end-to-end, AI-native meeting intelligence platform and accompanying acoustic research suite designed for Persian-language engineering and enterprise teams. While modern LLM tooling excels in English, Persian meetings suffer from mixed-script technical jargon (*Finglish* / English terms embedded in Persian speech), lack of structured task extraction, and fragmented institutional memory.

This B.Sc. thesis project addresses these challenges across two complementary tracks:
1. **Applied Multimodal AI System (`backend/` & `frontend/`):** A full-stack web application serving separated **English (default: `/en`, LTR)** and **Persian (`/fa`, RTL)** editions. It ingests raw meeting audio or transcripts, performs language-aware Gemini transcription (`POST /api/transcribe?lang=en|fa`), runs structured **Pydantic AI** agent pipelines for executive summarization, facilitation analysis, and action-item extraction, indexes discussions in a local **ChromaDB** vector store for citation-grounded RAG, and dispatches tasks directly to **Jira**.
2. **Audio & Acoustic Research (`notebooks/`):** Four experimental research studies exploring speech enhancement, acoustic scene analysis (including BEATs transformer representations), audio foundation models, and edge-cloud audio processing architectures.

---

## Interface Preview

| Meeting Dashboard (RTL) | Executive Summary & Insights | Cross-Meeting RAG Q&A |
| :---: | :---: | :---: |
| ![Home Dashboard](docs/screenshots/home.png) | ![Meeting Summary](docs/screenshots/meeting-summary.png) | ![Meeting RAG](docs/screenshots/meeting-rag.png) |

---

## System Architecture

```
                      ┌────────────────────────────────────────┐
                      │          Astro 5 Frontend (RTL)        │
                      │  Meeting Dashboard • Audio Recorder    │
                      └──────────────────┬─────────────────────┘
                                         │ REST API
                                         ▼
                      ┌────────────────────────────────────────┐
                      │          FastAPI Backend Engine        │
                      ├──────────────────┬─────────────────────┤
                      │ • Gemini Audio   │ • Pydantic AI Agents│
                      │   Transcriber    │   (Analysis / RAG / │
                      │ • Speaker & Tone │    Facilitation)    │
                      │   Normalization  │ • Jira Dispatcher   │
                      └─────────┬────────┴──────────┬──────────┘
                                │                   │
                                ▼                   ▼
                      ┌──────────────────┐ ┌──────────────────┐
                      │  SQLite Database │ │  ChromaDB (Local)│
                      │   (Structured)   │ │  (Vector Embed)  │
                      └──────────────────┘ └──────────────────┘
```

### Core Capabilities
- **Voice Ingestion & Transcription (`POST /api/transcribe`):** Browser-native audio recording and file upload powered by Google Gemini with structured Persian phonetic and technical-term adaptation.
- **Multi-Agent Pydantic AI Pipeline (`backend/agents/`):**
  - `analysis.py`: Generates executive summaries, key decisions, and structured action items with owner/deadline detection.
  - `facilitation.py`: Evaluates meeting quality, participation balance, and facilitation metrics.
  - `rag.py`: Semantic question-answering across historical meetings with source citation grounding.
- **Persistence & Semantic Indexing (`backend/services/`):** Embedded SQLite (`data/meetings.db`) for relational meeting state and local ChromaDB (`data/chroma/`) for vector embeddings.
- **Jira Synchronization:** Maps extracted action items directly to Jira issues with priority, issue type, and assignee resolution (`assignee_map.py`).

---

## Accompanying Acoustic & Audio Research (`notebooks/`)

Alongside the production web system, the `notebooks/` directory contains four reproducible research studies (each with its Jupyter notebook and compiled PDF report):

| Research Module | Focus Area | Artifacts |
| :--- | :--- | :--- |
| **Speech Enhancement** | Noise reduction and signal clarity pre-processing for downstream ASR | [Notebook](notebooks/speech_enhancement/speech_enhancement.ipynb) · [PDF](notebooks/speech_enhancement/speech-enhancement.pdf) |
| **Acoustic Scene Analysis** | Environmental audio representation learning using BEATs | [Notebook](notebooks/acoustic-scene-analysis/acoustic_scene_analysis.ipynb) · [PDF](notebooks/acoustic-scene-analysis/acoustic-scene-analysis.pdf) |
| **Audio Foundation Models** | Transfer learning and classification with audio foundation models | [Notebook](notebooks/audio-foundation-models/acoustic_scene_classification.ipynb) · [PDF](notebooks/audio-foundation-models/acoustic-scene-classification.pdf) |
| **Edge-Cloud Hearing** | Hybrid edge-cloud partitioning for low-latency audio processing | [Notebook](notebooks/edge-cloud-hearing/edge_cloud_audio_processing.ipynb) · [PDF](notebooks/edge-cloud-hearing/edge-cloud-audio-processing.pdf) |

---

## Academic Report & Offline Evaluation

An English academic report and a reproducible offline evaluation benchmark complement the codebase and Persian engineering docs:

- **Academic Report (`docs/paper/`):** [*Persian Meeting Intelligence: Grounded Question Answering and Structured Action Extraction for Code-Switched Persian Engineering Meetings*](docs/paper/Persian_Meeting_Intelligence_Academic_Paper.pdf) ([PDF](docs/paper/Persian_Meeting_Intelligence_Academic_Paper.pdf) · [Markdown](docs/paper/Persian_Meeting_Intelligence_Academic_Paper.md)) — documents the system architecture, typed Pydantic AI agents, SQLite FTS5 / ChromaDB grounding design, software verification across 18 pytest modules, offline retrieval benchmark, and RAG failure analysis.
- **Reproducible Offline Evaluation (`evaluation/`):** [`evaluation/eval_meeting_rag.py`](evaluation/eval_meeting_rag.py) and [`evaluation/eval_results.json`](evaluation/eval_results.json). Evaluates 30 annotated bilingual queries across the 151 turns in `data/synthetic/` comparing fixed 4-turn chunking (`40` chunks) against overlapping stride-2 windows (`74` chunks) across SQLite FTS5 BM25, word-and-trigram TF-IDF, and Hybrid RRF (`top_k = 4`), alongside a 24-utterance audit of the `rag.py` small-talk pre-filter:
  - Overlapping stride-2 windows raised intact multi-turn span coverage from `57.1%` (`8/14`) to `71.4%` (`10/14`) and lifted `Word+Char3 TF-IDF` `Recall@1` from `86.7%` to `90.0%` (`MRR@4 = 0.939`, `Recall@4 = 100.0%`), outperforming `FTS5 BM25` (`83.3%` `Recall@1`, `96.7%` `Recall@4`).
  - Auditing the `rag.py` small-talk pre-filter over 24 utterances yielded `91.7%` greeting recall (`11/12`) and `61.1%` precision (`66.7%` accuracy), exposing false positives from the 12-character fallback on terse unpunctuated queries (e.g., `Sprint 2`, `Confluence`).

```bash
python3 evaluation/eval_meeting_rag.py
```

---

## Technical Documentation (`docs/`)

Comprehensive architecture documents, Mermaid diagrams (`docs/diagrams/`), and printable PDFs (`docs/pdf/`) are included:
1. **Project Overview & Vision:** [HTML](docs/01-project-overview.html) · [PDF](docs/pdf/01-project-overview.pdf) — Problem statement, AI-native architecture, and evaluation KPIs.
2. **Technical Implementation:** [HTML](docs/02-implementation.html) · [PDF](docs/pdf/02-implementation.pdf) — Dataflow pipelines, RAG chunking/retrieval, agent schemas, and error recovery.
3. **Roadmap & Future Work:** [HTML](docs/03-roadmap-and-future-work.html) · [PDF](docs/pdf/03-roadmap-and-future-work.pdf) — Real-time meeting coaching, enterprise webhooks, MLOps, and future research directions.

---

## Quickstart & Setup

### Prerequisites
- **Python:** 3.11+
- **Node.js:** 20+
- **API Keys:** Google Gemini API key (configured via `.env`)

### 1. Configure Environment
```bash
cp .env.example .env
# Edit .env and add your GOOGLE_API_KEY (and optional Jira credentials)
```

### 2. Run Full Stack (Backend + Frontend)
```bash
chmod +x scripts/run-dev.sh
./scripts/run-dev.sh
```

Or run each service separately:
```bash
# Terminal 1 — FastAPI Backend
./scripts/run-backend.sh

# Terminal 2 — Astro Frontend
./scripts/run-frontend.sh
```
Once running, open **http://localhost:4321** (defaults to pure English at `/en`, or visit `/fa` / `?lang=fa` for pure Persian).

---

## Testing & Verification

The backend includes a modular `pytest` suite (`backend/tests/`) covering schemas, SQLite persistence, ChromaDB vector retrieval, Gemini error handling, facilitation reports, Jira mapping, and live API integration:

```bash
# Run unit and integration tests
./scripts/run-tests.sh

# Run live API integration tests (requires valid API key)
./scripts/run-live-tests.sh

# Run all test suites
./scripts/run-all-tests.sh
```

---

## Independent Research Extension — Privacy-Aware & Accountable Meeting Intelligence (2026)

> **Provenance Note:** The unmodified B.Sc. thesis codebase (graduated July 2026) is preserved at tag [`bsc-thesis-v1.0`](../../tree/bsc-thesis-v1.0). The post-graduation extension documented below adds privacy protection, evidence verification, human-in-the-loop oversight, and RAGAS/DeepEval benchmarking on top of the existing FastAPI / SQLite / ChromaDB / Pydantic AI architecture (implemented on branch `research-extension/privacy-rag` and merged to `main`).

### Added Architecture & Safeguards
1. **Hybrid Bilingual & International PII Protection ([`backend/services/privacy.py`](backend/services/privacy.py)):**
   - Supports `baseline`, `rule_based`, `llm_based`, and `hybrid` modes across Persian (`۰-۹`) and ASCII digits.
   - Detects Iranian National IDs (`NATIONAL_ID` with mod-11 checksum verification), Iranian & US/UK/EU phones (`PHONE`), Iranian & EU/UK IBANs (`IBAN`), `CARD`, `EMAIL`, `IP_ADDRESS`, `API_KEY`, Persian/English `PERSON` names, and Persian/English `ADDRESS` spans while filtering engineering false positives (`KAN-104`, `HTTP 401`, `280ms`, capitalized English engineering phrases).
   - Uses a session-scoped reversible `PseudonymVault` before external LLM calls in `ingest_meeting` and `ask_meeting`, plus `POST /api/privacy/scan`.
2. **Confidence-Aware Evidence Verification & Human Approval Before Jira Actions ([`backend/services/accountability.py`](backend/services/accountability.py)):**
   - `verify_rag_answer()` scores retrieved evidence coverage on every RAG response, attaches `confidence` + `unsupported_claim_rate`, and triggers explicit low-confidence abstention warnings in pure English or Persian.
   - `audit_jira_tasks()` checks transcript grounding confidence, assignee mapping, and PII exposure across extracted tasks; SQLite-backed `ApprovalStore` (`jira_approval_queue`, schema v4) gates uncertain or PII-bearing tasks (`POST /api/meetings/{id}/jira/verify`, `/jira/approvals`, `GET /api/approvals`, `POST /api/approvals/{id}/decide`).
3. **Separated English (Default `/en`) & Persian (`/fa`) Editions + Bilingual Audio Transcription:**
   - Dedicated SSR route trees (`/en`, `/en/tasks`, `/en/settings`, `/en/meeting/[id]` in LTR and `/fa`, `/fa/tasks`, `/fa/settings`, `/fa/meeting/[id]` in RTL) backed by language-isolated SQLite/Chroma queries (`language = 'en' | 'fa'`) and `POST /api/transcribe?lang=en|fa` in [`backend/services/audio_transcribe.py`](backend/services/audio_transcribe.py).
   - Shared Astro views in [`frontend/src/components/`](frontend/src/components/) expose RAG privacy mode selection, evidence confidence & PII redaction badges, interactive Jira verification, and a **Privacy & Governance** tab with live PII scanning and Approve/Reject actions.
4. **GDPR-Informed Technical Assessment & Research Reports:**
   - [`docs/GDPR_TECHNICAL_ASSESSMENT.md`](docs/GDPR_TECHNICAL_ASSESSMENT.md) — Maps architectural safeguards to GDPR Articles 5, 17, 25, 32, and 35 (*technical assessment only, not legal certification*).
   - [`docs/PRIVACY_UTILITY_RESEARCH_REPORT.md`](docs/PRIVACY_UTILITY_RESEARCH_REPORT.md) — Privacy–utility benchmark on synthetic code-switched Persian–English transcripts.
   - [`docs/BILINGUAL_MULTIMODAL_BENCHMARK_REPORT.md`](docs/BILINGUAL_MULTIMODAL_BENCHMARK_REPORT.md) — Controlled Persian vs. English & Text vs. Voice/ASR comparison across 10 paired meetings, 60 queries, and 10 voice recordings (`data/synthetic/audio/`).

### Summary of Measured Results (`evaluation/`)
- **Privacy–Utility Trade-off (`evaluation/eval_privacy_utility.py`):**
  - `baseline`: `PII-F1 = 0.000`, `Leakage = 0.722`, `Recall@4 = 1.000`, `232.9` tokens
  - `rule_based`: `PII-F1 = 0.955`, `Leakage = 0.000`, `Recall@4 = 1.000`, `211.7` tokens (`-9.1%`)
  - `llm_based`: `PII-F1 = 0.833`, `Leakage = 0.444`, `Recall@4 = 1.000`, `201.8` tokens (`-13.35%`)
  - **`hybrid`:** `PII-F1 = 1.000`, `Leakage = 0.000`, `Recall@1 = 1.000`, `Recall@4 = 1.000`, `MRR = 1.000`, `Utility = 1.000`, `201.8` tokens (`-13.35%`)
- **RAGAS (`0.4.4`) + DeepEval (`4.3.7`) (`evaluation/eval_ragas_deepeval.py`, offline judge across 15 queries):**
  - `hybrid` drops PII answer leakage from `0.867` to `0.000` while preserving RAGAS `Faithfulness = 1.000` / `ContextRecall = 1.000` / `ContextPrecision = 0.989` and improving RAGAS `AnswerRelevancy` (`0.371 -> 0.402`) and DeepEval `ContextualRelevancy` (`0.232 -> 0.260`).
- **Bilingual (FA vs. EN) & Multimodal (Text vs. Voice/ASR) Benchmark (`evaluation/eval_bilingual_comparison.py`, 10 paired meetings, 60 queries, 10 synthesized voice files, `hybrid` mode):**

| Slice | ASR WER / CER | PII F1 | Data Leakage | Recall@1 | MRR | Term Utility | RAGAS Faith. / Ctx.Prec. | DeepEval Faith. / Ctx.Rel. | Mean Latency |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: |
| `fa_text` | — | 0.9851 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 / 1.0000 | 1.0000 / 0.2497 | 2.173 ms |
| `fa_voice` | 0.1955 / 0.1284 | 0.8788 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 / 1.0000 | 1.0000 / 0.2793 | 1.480 ms |
| `en_text` | — | 1.0000 | 0.0000 | 0.9600 | 0.9800 | 1.0000 | 1.0000 / 1.0000 | 1.0000 / 0.2534 | 1.232 ms |
| `en_voice` | 0.0228 / 0.0185 | 0.9706 | 0.0000 | 0.9600 | 0.9800 | 1.0000 | 1.0000 / 1.0000 | 1.0000 / 0.2764 | 0.843 ms |

```bash
# Re-run full pytest verification (166 passed, 13 live skipped without paid keys)
GOOGLE_API_KEY=dummy-test-key PYTHONPATH=. .venv/bin/python -m pytest backend/tests -v

# Re-run Privacy-Utility, RAGAS/DeepEval, and Bilingual Text/Voice benchmarks
PYTHONPATH=. .venv/bin/python evaluation/generate_voice_cases.py
PYTHONPATH=. .venv/bin/python evaluation/eval_privacy_utility.py
PYTHONPATH=. .venv/bin/python evaluation/eval_ragas_deepeval.py
PYTHONPATH=. .venv/bin/python evaluation/eval_bilingual_comparison.py
```

---

## Academic Attribution

If referencing this project in academic or application materials:

```bibtex
@misc{zaheri2026persianmeeting,
  author       = {Zaheri, Arvin},
  title        = {Persian Meeting Intelligence: Grounded Question Answering and Structured Action Extraction for Code-Switched Persian Engineering Meetings},
  year         = {2026},
  howpublished = {B.Sc. Final Project (Course 7016018), University of Kurdistan},
  note         = {Supervised by Dr. Rojiar Pir Mohammadiani (https://research.uok.ac.ir/~rpirmohammadiani/en/); codebase, academic report, and acoustic notebooks},
  url          = {https://github.com/Rvin-zh/persian-meeting-intelligence}
}
```
