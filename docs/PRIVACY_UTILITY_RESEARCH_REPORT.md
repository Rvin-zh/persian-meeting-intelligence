# Privacy–Utility Trade-Off & Multi-Framework RAG Evaluation Report

> **Research Question:** *How does privacy-aware preprocessing affect information retrieval accuracy, answer grounding, and sensitive information leakage in code-switched Persian–English meeting intelligence systems?*

---

## 1. Experimental Setup

All experiments evaluate **synthetic code-switched Persian–English meeting transcripts** (`data/synthetic/privacy_benchmark_dataset.json`, 3 meetings, 18 turns, 21 annotated PII spans spanning `PERSON`, `PHONE`, `EMAIL`, `NATIONAL_ID`, `IBAN`, `CARD`, `ADDRESS`, `IP_ADDRESS`, and `API_KEY`, alongside deliberate non-PII technical traps including `KAN-104`, `KAN-208`, `HTTP 401/403`, `280ms`, `Sprint 4`, `v1.4.2`, and non-checksummed 10-digit build IDs `1111111111`).

No real human meeting data or confidential identifiers were used in benchmarking or model evaluation.

### Compared Preprocessing Strategies (`backend/services/privacy.py`)
1. **`baseline`**: Unmodified existing RAG pipeline (no PII detection or masking).
2. **`rule_based`**: Regex & pattern recognisers with fixed `[MASKED:<TYPE>]` replacement without contextual false-positive filtering.
3. **`llm_based`**: Contextual NER matching honorifics, conversational spans, emails, phones, and addresses without strict financial/checksum patterns (deterministic offline contextual matcher by default, optional Gemini extractor hook when enabled).
4. **`hybrid`**: Combines bilingual rule recognisers (with Iranian National ID mod-11 checksum verification), technical false-positive filtering, contextual NER, and deterministic per-session reversible `PseudonymVault` placeholders (`<PERSON_1>`, `<PHONE_1>`, `<IBAN_1>`, ...).

---

## 2. Privacy–Utility Trade-Off Results (`evaluation/privacy_utility_results.json`)

Executed across 18 annotated bilingual queries (15 answerable, 3 unanswerable abstention tests) and 5 extracted Jira tasks via [`evaluation/eval_privacy_utility.py`](../evaluation/eval_privacy_utility.py):

| Mode | PII Precision | PII Recall | PII F1 | Answer Leakage Rate | Recall@1 | Recall@4 | MRR | Unsupported Claim Rate | Utility (Term Pres.) | Mean Latency (ms) | Prompt Tokens (Delta) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`baseline`** | 0.000 | 0.000 | 0.000 | **0.722** (13/18) | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 (16/16) | 2.943 | 232.9 (0.0%) |
| **`rule_based`** | 0.913 | 1.000 | 0.955 | **0.000** (0/18) | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 (16/16) | 2.409 | 211.7 (-9.1%) |
| **`llm_based`** | 1.000 | 0.714 | 0.833 | **0.444** (8/18) | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 (16/16) | 2.266 | 201.8 (-13.35%) |
| **`hybrid`** | **1.000** | **1.000** | **1.000** | **0.000** (0/18) | **1.000** | **1.000** | **1.000** | **0.000** | **1.000** (16/16) | **2.237** | **201.8 (-13.35%)** |

Additional observed signals:
- **Abstention Accuracy:** `1.000` across all modes (unanswerable budget/CEO queries were correctly abstained via explicit refusal / low-confidence evidence checks).
- **Human Oversight (Jira Audit):** Escalation rate `1.000` (`5/5` tasks requiring human verification due to unmapped assignee or embedded PII), with **`0.000` unnecessary interventions**.

### Key Experimental Findings
1. **Why `rule_based` loses precision (`0.913`):** Without mod-11 checksum validation and false-positive filtering, build IDs such as `1111111111` (2 false positives across rule checks) get unnecessarily redacted.
2. **Why pure contextual (`llm_based`) leaks (`0.444`):** Without deterministic token recognisers, structured identifiers embedded mid-sentence — Iranian `IR...` IBANs, 16-digit card numbers (`6037-9971-...`), API secrets (`sk-proj-...`), IP addresses (`192.168.14.22`), and standalone National IDs — survive into generated answers (`8/18` queries leaked).
3. **Why `hybrid` dominates the trade-off:** Hybrid achieves **`1.000` PII F1** and **`0.000` leakage**, while preserving **`100%` of retrieval (`R@1=1.0`, `MRR=1.0`) and critical technical/action-item terms (`KAN-104`, `KAN-208`, `rate limiter`, `right to erasure`)** — and actually reduces prompt tokens by **`13.35%`**.

---

## 3. RAGAS & DeepEval Comparative Evaluation (`evaluation/ragas_deepeval_results.json`)

Executed using genuine **RAGAS (`0.4.4`)** (`EvaluationDataset`, `SingleTurnSample`, `Faithfulness`, `ResponseRelevancy`, `ContextPrecision`, `ContextRecall`) and **DeepEval (`4.3.7`)** (`LLMTestCase`, `FaithfulnessMetric`, `AnswerRelevancyMetric`, `ContextualRelevancyMetric`) over all 15 answerable bilingual queries via [`evaluation/eval_ragas_deepeval.py`](../evaluation/eval_ragas_deepeval.py) (offline deterministic judge mode):

| Mode | n | PII Leakage Rate | RAGAS Faithfulness | RAGAS Answer Relevancy | RAGAS Context Precision | RAGAS Context Recall | DeepEval Faithfulness | DeepEval Answer Relevancy | DeepEval Contextual Relevancy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`baseline`** | 15 | 0.867 | 1.000 | 0.371 | 0.989 | 1.000 | 1.000 | 1.000 | 0.232 |
| **`hybrid`** | 15 | **0.000** | 1.000 | **0.402** | 0.989 | 1.000 | 1.000 | 1.000 | **0.260** |

Replacing noisy multi-character raw secrets/IBANs with uniform typed pseudonyms (`<IBAN_1>`, `<API_KEY_1>`) eliminated PII leakage completely (`0.867 -> 0.000`) while slightly **improving** both RAGAS `AnswerRelevancy` (`0.371 -> 0.402`) and DeepEval `ContextualRelevancy` (`0.232 -> 0.260`).

---

## 4. Reproducing Both Evaluations

```bash
# 1. Privacy-Utility benchmark (4 modes x 7 metric categories)
PYTHONPATH=. .venv/bin/python evaluation/eval_privacy_utility.py

# 2. RAGAS + DeepEval benchmark (offline deterministic judge)
PYTHONPATH=. .venv/bin/python evaluation/eval_ragas_deepeval.py

# 3. Optional: Run RAGAS + DeepEval with live OpenAI LLM-as-judge
GLASSLINE_LIVE_EVAL_JUDGE=1 OPENAI_API_KEY=... PYTHONPATH=. .venv/bin/python evaluation/eval_ragas_deepeval.py
```
