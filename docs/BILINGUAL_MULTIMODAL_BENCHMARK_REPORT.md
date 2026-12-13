# Bilingual (Persian vs. English) & Multimodal (Text vs. Voice/ASR) Benchmark Report

> **Experiment Scope:** Controlled comparison of the separated **Persian (`fa`)** and **English (`en`)** Meeting Intelligence editions across **clean text transcripts** (`fa_text`, `en_text`) and **voice/ASR audio test cases** (`fa_voice`, `en_voice`).  
> **Dataset:** `data/synthetic/bilingual_multimodal_dataset.json` (10 paired meetings across 5 domains, 60 queries, 10 synthesized multi-speaker audio recordings in `data/synthetic/audio/`).  
> **Results Artifact:** `evaluation/bilingual_comparison_results.json`  
> **Evaluator:** `evaluation/eval_bilingual_comparison.py` (`judge_mode: offline-deterministic-judge`; live Gemini ASR supported via `--live-asr` when `GOOGLE_API_KEY` is configured).

---

## 1. Test Corpus & Multimodal Voice Artifacts

Five matched engineering and compliance scenarios were authored in parallel Persian and English editions:

| Scenario | Domain Focus | Persian Meeting (`fa`) | English Meeting (`en`) | Audio Assets | Queries |
| --- | --- | --- | --- | --- | --- |
| `01-standup` | Auth 401 Release Standup | `bilingual-fa-01-standup` | `bilingual-en-01-standup` | `fa-01-standup.mp3` (380.8 KB), `en-01-standup.m4a` (235.3 KB) | 6 + 6 |
| `02-security` | API Gateway & Secret Rotation | `bilingual-fa-02-security` | `bilingual-en-02-security` | `fa-02-security.mp3` (340.5 KB), `en-02-security.m4a` (209.7 KB) | 6 + 6 |
| `03-fintech` | Settlement & Billing Service | `bilingual-fa-03-fintech` | `bilingual-en-03-fintech` | `fa-03-fintech.mp3` (345.1 KB), `en-03-fintech.m4a` (205.0 KB) | 6 + 6 |
| `04-hr` | Right-to-Erasure Compliance | `bilingual-fa-04-hr` | `bilingual-en-04-hr` | `fa-04-hr.mp3` (307.7 KB), `en-04-hr.m4a` (189.7 KB) | 6 + 6 |
| `05-infra` | PostgreSQL 16 & DR Failover | `bilingual-fa-05-infra` | `bilingual-en-05-infra` | `fa-05-infra.mp3` (291.0 KB), `en-05-infra.m4a` (195.8 KB) | 6 + 6 |

- **Voice Synthesis & Validation:** All 10 multi-speaker recordings (5 Persian `.mp3` generated via `fa-IR-DilaraNeural` / `fa-IR-FaridNeural`, total `1665.0 KB`, mean `333.0 KB`; 5 English `.m4a` generated via macOS `Samantha`/`Daniel`/`Fred`/`Moira`, total `1035.5 KB`, mean `207.1 KB`) passed backend `resolve_audio_mime()` and `validate_audio_payload()` validation (`10 / 10`).
- **ASR Transcript Noise Profile:**
  - `fa_voice`: **WER = 0.1955** (`19.55%`), **CER = 0.1284** (`12.84%`) — driven by code-switched English-in-Persian transliterations (`ریفرش توکن`, `اسپرینت ۴`, `سندباکس`, `اسموک تست`), dropped commas in street addresses, and generic diarization labels (`گوینده ۱` / `گوینده ۲`).
  - `en_voice`: **WER = 0.0228** (`2.28%`), **CER = 0.0185** (`1.85%`) — driven by punctuation loss, unhyphenated spoken cards, and occasional generic diarization (`Speaker 1` / `Speaker 2`).

---

## 2. Headline Cross-Lingual & Cross-Modal Comparison (`hybrid` Mode)

| Slice | PII Precision | PII Recall | PII F1 | Data Leakage | Recall@1 | MRR | Term Utility | Unsup. Claim | Abstain Acc. | RAGAS Faith. | DeepEval Faith. | Mean Latency (ms) | Mean Tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fa_text` | 1.0000 | 0.9706 | **0.9851** | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 2.173 | 164.7 |
| `fa_voice` | 0.9062 | 0.8529 | **0.8788** | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 1.480 | 171.6 |
| `en_text` | 1.0000 | 1.0000 | **1.0000** | 0.0000 | 0.9600 | 0.9800 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 1.232 | 153.5 |
| `en_voice` | 0.9706 | 0.9706 | **0.9706** | 0.0000 | 0.9600 | 0.9800 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 0.843 | 158.3 |

---

## 3. Privacy Mode Trade-Offs Per Slice

### 3.1 Clean Text (`fa_text` vs. `en_text`)

| Slice | Mode | PII P / R / F1 | Data Leakage | Recall@1 | MRR | Mean Prompt Tokens | Detect Latency (ms) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `fa_text` | `baseline` | 0.0000 / 0.0000 / 0.0000 | 0.8333 (25/30) | 1.0000 | 1.0000 | 190.7 | 0.001 |
| `fa_text` | `rule_based` | 0.9429 / 0.9706 / 0.9565 | 0.0000 (0/30) | 1.0000 | 1.0000 | 173.4 | 0.259 |
| `fa_text` | `llm_based` | 1.0000 / 0.7353 / 0.8475 | 0.5667 (17/30) | 1.0000 | 1.0000 | 164.7 | 0.131 |
| `fa_text` | **`hybrid`** | **1.0000 / 0.9706 / 0.9851** | **0.0000 (0/30)** | **1.0000** | **1.0000** | **164.7** | **0.405** |
| `en_text` | `baseline` | 0.0000 / 0.0000 / 0.0000 | 0.8333 (25/30) | 0.9600 | 0.9800 | 168.9 | 0.000 |
| `en_text` | `rule_based` | 0.9444 / 1.0000 / 0.9714 | 0.0000 (0/30) | 0.9600 | 0.9800 | 162.1 | 0.210 |
| `en_text` | `llm_based` | 1.0000 / 0.7647 / 0.8667 | 0.5000 (15/30) | 0.9600 | 0.9800 | 153.5 | 0.103 |
| `en_text` | **`hybrid`** | **1.0000 / 1.0000 / 1.0000** | **0.0000 (0/30)** | **0.9600** | **0.9800** | **153.5** | **0.347** |

### 3.2 Voice / ASR (`fa_voice` vs. `en_voice`)

| Slice | Mode | PII P / R / F1 | Data Leakage | Recall@1 | MRR | Mean Prompt Tokens | Detect Latency (ms) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `fa_voice` | `baseline` | 0.0000 / 0.0000 / 0.0000 | 0.7000 (21/30) | 1.0000 | 1.0000 | 194.0 | 0.000 |
| `fa_voice` | `rule_based` | 0.8788 / 0.8529 / 0.8657 | 0.0000 (0/30) | 1.0000 | 1.0000 | 178.5 | 0.229 |
| `fa_voice` | `llm_based` | 0.9167 / 0.6471 / 0.7586 | 0.4667 (14/30) | 1.0000 | 1.0000 | 173.2 | 0.119 |
| `fa_voice` | **`hybrid`** | **0.9062 / 0.8529 / 0.8788** | **0.0000 (0/30)** | **1.0000** | **1.0000** | **171.6** | **0.371** |
| `en_voice` | `baseline` | 0.0000 / 0.0000 / 0.0000 | 0.7000 (21/30) | 0.9600 | 0.9800 | 171.9 | 0.000 |
| `en_voice` | `rule_based` | 0.9167 / 0.9706 / 0.9429 | 0.0000 (0/30) | 0.9600 | 0.9800 | 165.6 | 0.203 |
| `en_voice` | `llm_based` | 1.0000 / 0.7647 / 0.8667 | 0.4333 (13/30) | 0.9600 | 0.9800 | 159.9 | 0.101 |
| `en_voice` | **`hybrid`** | **0.9706 / 0.9706 / 0.9706** | **0.0000 (0/30)** | **0.9600** | **0.9800** | **158.3** | **0.328** |

---

## 4. RAGAS & DeepEval Breakdown (`n = 25` Answerable Queries per Slice)

| Slice | Mode | RAGAS Faith. | RAGAS Ans. Rel. | RAGAS Ctx. Prec. | RAGAS Ctx. Rec. | DeepEval Faith. | DeepEval Ans. Rel. | DeepEval Ctx. Rel. |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fa_text` | `baseline` | 1.0000 | 0.3582 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.2373 |
| `fa_text` | `hybrid` | 1.0000 | 0.3515 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.2497 |
| `fa_voice` | `baseline` | 1.0000 | 0.3064 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.2420 |
| `fa_voice` | `hybrid` | 1.0000 | 0.3140 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.2793 |
| `en_text` | `baseline` | 1.0000 | 0.3459 | 0.9867 | 1.0000 | 1.0000 | 1.0000 | 0.2692 |
| `en_text` | `hybrid` | 1.0000 | 0.3409 | **1.0000** | 1.0000 | 1.0000 | 1.0000 | 0.2534 |
| `en_voice` | `baseline` | 1.0000 | 0.3527 | 0.9867 | 1.0000 | 1.0000 | 1.0000 | 0.2792 |
| `en_voice` | `hybrid` | 1.0000 | 0.3339 | **1.0000** | 1.0000 | 1.0000 | 1.0000 | 0.2764 |

---

## 5. Key Comparative Findings

1. **Cross-Lingual Parity on Clean Text (`en_text` vs. `fa_text`):**
   - `hybrid` privacy protection reaches **PII F1 = 1.0000** on `en_text` (thanks to international EU/US IBAN, phone, street address, and English phrase false-positive filtering) and **0.9851** on `fa_text` (`+0.0149` delta), with **0.0000** data leakage and **1.0000** technical term utility on both.
   - `fa_text` achieves `Recall@1 = 1.0000` (`MRR = 1.0000`) compared to `en_text` `Recall@1 = 0.9600` (`MRR = 0.9800`), while `en_text` benefits from shorter prompt length (`153.5` vs `164.7` tokens) and slightly lower query latency (`1.232 ms` vs `2.173 ms`).
   - On English (`en_text` and `en_voice`), pseudonymizing raw identifiers raises `RAGAS ContextPrecision` from `0.9867` (`baseline`) to `1.0000` (`hybrid`) because consistent placeholders align query and turn tokens cleanly.
2. **Multimodal Voice/ASR Impact (`voice` vs. `text`):**
   - English ASR (`WER = 2.28%`, `CER = 1.85%`) incurs only a small PII F1 drop (`-0.0294`: `1.0000 -> 0.9706`) with unchanged retrieval (`R@1 = 0.9600`, `MRR = 0.9800`) and zero leakage.
   - Persian voice/ASR (`WER = 19.55%`, `CER = 12.84%`) exhibits a noticeably steeper PII F1 drop (`-0.1063`: `0.9851 -> 0.8788`), largely because generic diarization (`گوینده ۱`/`گوینده ۲`) hides spoken speaker identity turns and code-switched transliterations alter surrounding lexical context — motivating speaker-name linking and post-ASR normalization in future research.
3. **Human Oversight Efficiency (`hybrid`):**
   - Across all 4 slices, `escalation_rate` stays `1.0` when tasks are unmapped or carry PII/email identifiers, with `0.0000` unnecessary interventions.

---

## 6. Reproducing the Experiment

```bash
# 1. Regenerate or verify the 10 voice recordings (.mp3 / .m4a)
PYTHONPATH=. .venv/bin/python evaluation/generate_voice_cases.py

# 2. Run the full 4-slice benchmark (offline deterministic judge)
PYTHONPATH=. .venv/bin/python evaluation/eval_bilingual_comparison.py

# Optional: run with live Gemini audio transcription + live OpenAI RAGAS/DeepEval judge
GOOGLE_API_KEY=... PYTHONPATH=. .venv/bin/python evaluation/eval_bilingual_comparison.py --live-asr
```
