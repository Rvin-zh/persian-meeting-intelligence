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
1. **Applied Multimodal AI System (`backend/` & `frontend/`):** A full-stack RTL web application that ingests raw meeting audio or transcripts, performs Persian-adapted transcription via Google Gemini, runs structured **Pydantic AI** agent pipelines for executive summarization, facilitation analysis, and action-item extraction, indexes discussions in a local **ChromaDB** vector store for citation-grounded cross-meeting RAG, and dispatches tasks directly to **Jira**.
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
Once running, open **http://localhost:4321**.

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
