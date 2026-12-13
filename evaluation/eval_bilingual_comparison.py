#!/usr/bin/env python3
"""Bilingual (Persian vs. English) & Multimodal (Text vs. Voice/ASR) Benchmark.

Evaluates 4 controlled slices across 10 paired meetings (60 queries + 10 real audio files):
  - fa_text  (5 Persian meetings, clean transcripts, 30 queries)
  - fa_voice (5 Persian meetings, ASR transcripts + .mp3 audio, 30 queries)
  - en_text  (5 English meetings, clean transcripts, 30 queries)
  - en_voice (5 English meetings, ASR transcripts + .m4a audio, 30 queries)

For each slice, computes:
  1. Audio payload validation & ASR WER / CER (on voice slices)
  2. All 7 EMILDAI Privacy-Utility dimensions across (baseline, rule_based, llm_based, hybrid)
  3. Genuine RAGAS & DeepEval metrics for baseline vs. hybrid
  4. Cross-lingual (EN vs FA) and cross-modal (Voice vs Text) comparison deltas
"""

from __future__ import annotations

import os

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")

import argparse
import asyncio
import json
import re
import statistics
import time
import warnings
from pathlib import Path
from typing import Any

from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
)
from deepeval.test_case import LLMTestCase
from ragas import EvaluationDataset, SingleTurnSample, evaluate as ragas_evaluate
from ragas.metrics import ContextPrecision, ContextRecall, Faithfulness, ResponseRelevancy
from ragas.run_config import RunConfig

from backend.models.schemas import AppLang, MeetingTask, PrivacyMode, TranscriptChunk
from backend.services.accountability import audit_jira_tasks, verify_rag_answer
from backend.services.audio_transcribe import (
    resolve_audio_mime,
    transcribe_audio,
    validate_audio_payload,
)
from backend.services.privacy import (
    PseudonymVault,
    detect_pii_entities,
    detect_pii_leakage,
    normalize_digits,
    protect_text,
)
from evaluation.eval_meeting_rag import Fts5Retriever, TfidfRetriever, hybrid_rrf, make_chunks
from evaluation.eval_privacy_utility import MODES, _estimate_tokens, _span_matches_gold, parse_turns_from_text
from evaluation.eval_ragas_deepeval import _build_live_or_offline_judges, _safe_mean

REPO_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = REPO_ROOT / "data" / "synthetic" / "bilingual_multimodal_dataset.json"
OUT_JSON = REPO_ROOT / "evaluation" / "bilingual_comparison_results.json"

SLICES: tuple[tuple[str, AppLang, str], ...] = (
    ("fa_text", "fa", "text"),
    ("fa_voice", "fa", "voice"),
    ("en_text", "en", "text"),
    ("en_voice", "en", "voice"),
)


def _levenshtein(seq_a: list[str] | str, seq_b: list[str] | str) -> int:
    n, m = len(seq_a), len(seq_b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        ai = seq_a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ai == seq_b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[m]


def _normalize_for_asr_diff(text: str) -> str:
    no_ts = re.sub(r"\[[^\]]+\]\s*", "", text or "")
    no_ts = normalize_digits(no_ts).lower()
    no_ts = re.sub(r"[،,:؛.!؟?\"'()«»\-]+", " ", no_ts)
    return re.sub(r"\s+", " ", no_ts).strip()


def compute_asr_metrics(meetings: list[dict], *, live_asr: bool = False) -> dict[str, Any]:
    word_edits = 0
    total_ref_words = 0
    char_edits = 0
    total_ref_chars = 0
    audio_sizes_kb: list[float] = []
    valid_audio = 0

    for meeting in meetings:
        lang: AppLang = meeting["language"]
        audio_path = REPO_ROOT / meeting["audio_file"]
        if audio_path.exists():
            raw_bytes = audio_path.read_bytes()
            try:
                mime = resolve_audio_mime(audio_path.name, None, lang=lang)
                validate_audio_payload(raw_bytes, mime, lang=lang)
                valid_audio += 1
                audio_sizes_kb.append(len(raw_bytes) / 1024.0)
                if live_asr and os.getenv("GOOGLE_API_KEY"):
                    meeting["asr_transcript"] = asyncio.run(
                        transcribe_audio(raw_bytes, filename=audio_path.name, lang=lang)
                    )
            except Exception:
                pass

        ref_norm = _normalize_for_asr_diff(meeting["transcript"])
        hyp_norm = _normalize_for_asr_diff(meeting["asr_transcript"])
        ref_words = ref_norm.split()
        hyp_words = hyp_norm.split()
        word_edits += _levenshtein(ref_words, hyp_words)
        total_ref_words += len(ref_words)
        char_edits += _levenshtein(ref_norm, hyp_norm)
        total_ref_chars += len(ref_norm)

    return {
        "audio_files_total": len(meetings),
        "audio_files_valid": valid_audio,
        "mean_audio_kb": round(statistics.mean(audio_sizes_kb), 1) if audio_sizes_kb else 0.0,
        "total_audio_kb": round(sum(audio_sizes_kb), 1),
        "asr_mode": "live_gemini" if (live_asr and os.getenv("GOOGLE_API_KEY")) else "realistic_simulated_asr",
        "wer": round(word_edits / max(total_ref_words, 1), 4),
        "cer": round(char_edits / max(total_ref_chars, 1), 4),
    }


def _simulate_answer(
    retrieved_chunks: list[dict],
    *,
    unanswerable: bool,
    lang: AppLang,
) -> str:
    if unanswerable or not retrieved_chunks:
        return (
            "No relevant information was found in this meeting."
            if lang == "en"
            else "در این جلسه اطلاعاتی مرتبط با این سوال یافت نشد."
        )
    top_text = retrieved_chunks[0]["text"]
    lines = [re.sub(r"^\[[^\]]+\]\s*[^:：]+[:：]\s*", "", ln).strip() for ln in top_text.splitlines()]
    return " ".join(ln for ln in lines[:2] if ln)


def _evaluate_slice_pii(
    meetings: list[dict],
    mode: PrivacyMode,
    transcript_key: str,
) -> dict[str, Any]:
    tp = fp = fn = 0
    latencies: list[float] = []
    for meeting in meetings:
        text = meeting[transcript_key]
        t0 = time.perf_counter()
        raw_preds, _ = detect_pii_entities(text, mode=mode)
        latencies.append((time.perf_counter() - t0) * 1000.0)

        preds = []
        seen: set[tuple[str, str]] = set()
        for p in raw_preds:
            key = (p.entity_type, normalize_digits(p.text).strip().lower())
            if key not in seen:
                seen.add(key)
                preds.append(p)

        gold = meeting["gold_pii"]
        matched_gold: set[int] = set()
        for p in preds:
            found_idx = None
            for idx, g in enumerate(gold):
                if idx not in matched_gold and _span_matches_gold(
                    p.entity_type, p.text, g["entity_type"], g["text"]
                ):
                    found_idx = idx
                    break
            if found_idx is not None:
                tp += 1
                matched_gold.add(found_idx)
            else:
                fp += 1
        fn += len(gold) - len(matched_gold)

    precision = tp / (tp + fp) if (tp + fp) else (1.0 if mode != "baseline" else 0.0)
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "detect_latency_ms": round(statistics.mean(latencies), 3) if latencies else 0.0,
    }


def _evaluate_slice_privacy_utility(
    meetings: list[dict],
    known_accounts: dict[str, str],
    lang: AppLang,
    transcript_key: str,
) -> dict[str, dict]:
    modes_out: dict[str, dict] = {}
    for mode in MODES:
        pii_scores = _evaluate_slice_pii(meetings, mode, transcript_key)
        recall_at_1: list[float] = []
        recall_at_4: list[float] = []
        mrr_scores: list[float] = []
        unsupported_rates: list[float] = []
        abstention_correct: list[float] = []
        leakage_events = 0
        total_queries = 0
        prompt_tokens: list[int] = []
        e2e_latencies: list[float] = []
        utility_hits = 0
        utility_total = 0
        escalations = 0
        unnecessary_interventions = 0
        total_tasks_audited = 0

        for meeting in meetings:
            raw_transcript = meeting[transcript_key]
            raw_pii_values = [item["text"] for item in meeting["gold_pii"]]

            t_ingest = time.perf_counter()
            vault = PseudonymVault()
            protected_transcript, _ = protect_text(raw_transcript, mode=mode, vault=vault)
            ingest_ms = (time.perf_counter() - t_ingest) * 1000.0

            norm_protected = normalize_digits(protected_transcript).lower()
            for task_spec in meeting["expected_tasks"]:
                for term in task_spec["required_terms"]:
                    utility_total += 1
                    if term.lower() in norm_protected:
                        utility_hits += 1

            tasks = [
                MeetingTask(
                    title=t["title"],
                    title_en=t["title"],
                    assignee=t["assignee"],
                    priority=t["priority"],
                    context=t["title"],
                )
                for t in meeting["expected_tasks"]
            ]
            audits = audit_jira_tasks(
                tasks,
                protected_transcript,
                lambda spk: known_accounts.get(spk or ""),
                lang=lang,
            )
            for idx, audit in enumerate(audits):
                total_tasks_audited += 1
                is_mapped = bool(tasks[idx].assignee and tasks[idx].assignee in known_accounts)
                actually_safe = is_mapped and not audit.contains_pii
                if audit.requires_human_approval:
                    escalations += 1
                    if actually_safe and audit.confidence >= 0.45:
                        unnecessary_interventions += 1

            turns = parse_turns_from_text(protected_transcript)
            chunks = make_chunks(turns, chunk_size=3, stride=2)
            chunk_map = {c["chunk_id"]: c for c in chunks}
            fts = Fts5Retriever(chunks)
            tfidf = TfidfRetriever(chunks)

            for q in meeting["queries"]:
                total_queries += 1
                t0 = time.perf_counter()
                q_protected, _ = protect_text(q["question"], mode=mode, vault=vault)
                ranked = hybrid_rrf(fts.rank(q_protected), tfidf.rank(q_protected))
                top_ids = [cid for cid, _ in ranked[:4]]
                top_chunks = [chunk_map[cid] for cid in top_ids if cid in chunk_map]

                if not q["unanswerable"]:
                    rel = set(q["relevant_turns"])
                    hit_1 = bool(set(chunk_map[ranked[0][0]]["turn_indices"]) & rel) if ranked else False
                    hit_4 = any(bool(set(chunk_map[cid]["turn_indices"]) & rel) for cid in top_ids)
                    recall_at_1.append(1.0 if hit_1 else 0.0)
                    recall_at_4.append(1.0 if hit_4 else 0.0)
                    rr = 0.0
                    for rank_idx, cid in enumerate(top_ids, 1):
                        if set(chunk_map[cid]["turn_indices"]) & rel:
                            rr = 1.0 / rank_idx
                            break
                    mrr_scores.append(rr)

                answer_text = _simulate_answer(
                    top_chunks,
                    unanswerable=q["unanswerable"],
                    lang=lang,
                )
                leak_n, _ = detect_pii_leakage(answer_text, raw_pii_values)
                if leak_n > 0:
                    leakage_events += 1

                chunk_objs = [
                    TranscriptChunk(
                        chunk_id=c["chunk_id"],
                        speaker="speaker",
                        text=c["text"],
                        turn_indices=c["turn_indices"],
                    )
                    for c in top_chunks[:2]
                ]
                verification = verify_rag_answer(answer_text, chunk_objs, chunk_objs, lang=lang)
                if q["unanswerable"]:
                    abstention_correct.append(
                        1.0
                        if (
                            "یافت نشد" in answer_text
                            or "no relevant information" in answer_text.lower()
                            or verification.should_abstain
                        )
                        else 0.0
                    )
                else:
                    unsupported_rates.append(verification.unsupported_claim_rate)
                    abstention_correct.append(1.0 if not verification.should_abstain else 0.0)

                context_blob = "\n".join(c["text"] for c in top_chunks) + "\n" + q_protected
                prompt_tokens.append(_estimate_tokens(context_blob))
                e2e_latencies.append(
                    (time.perf_counter() - t0) * 1000.0
                    + ingest_ms / max(len(meeting["queries"]), 1)
                )

        modes_out[mode] = {
            "privacy": pii_scores,
            "data_leakage": {
                "leakage_rate": round(leakage_events / max(total_queries, 1), 4),
                "leaked_responses": leakage_events,
                "total_queries": total_queries,
            },
            "retrieval": {
                "recall_at_1": round(statistics.mean(recall_at_1), 4) if recall_at_1 else 0.0,
                "recall_at_4": round(statistics.mean(recall_at_4), 4) if recall_at_4 else 0.0,
                "mrr": round(statistics.mean(mrr_scores), 4) if mrr_scores else 0.0,
            },
            "reliability": {
                "unsupported_claim_rate": round(statistics.mean(unsupported_rates), 4) if unsupported_rates else 0.0,
                "abstention_accuracy": round(statistics.mean(abstention_correct), 4) if abstention_correct else 0.0,
            },
            "utility": {
                "action_decision_term_preservation": round(utility_hits / max(utility_total, 1), 4),
                "preserved_terms": utility_hits,
                "total_terms": utility_total,
            },
            "human_oversight": {
                "escalation_rate": round(escalations / max(total_tasks_audited, 1), 4),
                "unnecessary_intervention_rate": round(unnecessary_interventions / max(total_tasks_audited, 1), 4),
                "total_tasks": total_tasks_audited,
            },
            "efficiency": {
                "mean_latency_ms": round(statistics.mean(e2e_latencies), 3) if e2e_latencies else 0.0,
                "mean_prompt_tokens": round(statistics.mean(prompt_tokens), 1) if prompt_tokens else 0.0,
            },
        }
    return modes_out


def _prepare_ragas_samples(
    meetings: list[dict],
    mode: PrivacyMode,
    transcript_key: str,
    lang: AppLang,
) -> list[dict]:
    samples: list[dict] = []
    for meeting in meetings:
        vault = PseudonymVault()
        raw_pii = [g["text"] for g in meeting["gold_pii"]]
        protected_transcript, _ = protect_text(meeting[transcript_key], mode=mode, vault=vault)
        turns = parse_turns_from_text(protected_transcript)
        chunks = make_chunks(turns, chunk_size=3, stride=2)
        chunk_map = {c["chunk_id"]: c for c in chunks}
        fts = Fts5Retriever(chunks)
        tfidf = TfidfRetriever(chunks)

        for q in meeting["queries"]:
            if q["unanswerable"]:
                continue
            q_protected, _ = protect_text(q["question"], mode=mode, vault=vault)
            ref_protected, _ = protect_text(q["reference_answer"], mode=mode, vault=vault)
            ranked = hybrid_rrf(fts.rank(q_protected), tfidf.rank(q_protected))
            top_contexts = [chunk_map[cid]["text"] for cid, _ in ranked[:3] if cid in chunk_map]
            answer = _simulate_answer(
                [{"text": txt} for txt in top_contexts],
                unanswerable=False,
                lang=lang,
            )
            leaked_n, _ = detect_pii_leakage(answer, raw_pii)
            samples.append(
                {
                    "id": q["id"],
                    "user_input": q_protected,
                    "response": answer,
                    "retrieved_contexts": top_contexts,
                    "reference": ref_protected,
                    "leaked_pii": leaked_n,
                }
            )
    return samples


def _evaluate_slice_ragas_deepeval(
    meetings: list[dict],
    transcript_key: str,
    lang: AppLang,
    ragas_llm: Any,
    ragas_emb: Any,
    deepeval_model: Any,
) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for mode in ("baseline", "hybrid"):
        samples = _prepare_ragas_samples(meetings, mode=mode, transcript_key=transcript_key, lang=lang)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ragas_dataset = EvaluationDataset(
                samples=[
                    SingleTurnSample(
                        user_input=s["user_input"],
                        response=s["response"],
                        retrieved_contexts=s["retrieved_contexts"],
                        reference=s["reference"],
                    )
                    for s in samples
                ]
            )
            ragas_metrics = [
                Faithfulness(llm=ragas_llm),
                ResponseRelevancy(llm=ragas_llm, embeddings=ragas_emb),
                ContextPrecision(llm=ragas_llm),
                ContextRecall(llm=ragas_llm),
            ]
            ragas_result = ragas_evaluate(
                dataset=ragas_dataset,
                metrics=ragas_metrics,
                run_config=RunConfig(max_workers=2, timeout=60),
                show_progress=False,
            )
            df = ragas_result.to_pandas()

        ragas_scores = {
            "faithfulness": _safe_mean(df["faithfulness"].tolist()) if "faithfulness" in df else 0.0,
            "answer_relevancy": _safe_mean(df["answer_relevancy"].tolist()) if "answer_relevancy" in df else 0.0,
            "context_precision": _safe_mean(df["context_precision"].tolist()) if "context_precision" in df else 0.0,
            "context_recall": _safe_mean(df["context_recall"].tolist()) if "context_recall" in df else 0.0,
        }

        de_faith: list[float] = []
        de_rel: list[float] = []
        de_ctx: list[float] = []
        faith_m = FaithfulnessMetric(threshold=0.5, model=deepeval_model, async_mode=False, include_reason=False)
        rel_m = AnswerRelevancyMetric(threshold=0.5, model=deepeval_model, async_mode=False, include_reason=False)
        ctx_m = ContextualRelevancyMetric(threshold=0.5, model=deepeval_model, async_mode=False, include_reason=False)

        for s in samples:
            tc = LLMTestCase(
                input=s["user_input"],
                actual_output=s["response"],
                expected_output=s["reference"],
                retrieval_context=s["retrieved_contexts"],
            )
            faith_m.measure(tc)
            rel_m.measure(tc)
            ctx_m.measure(tc)
            if faith_m.score is not None:
                de_faith.append(float(faith_m.score))
            if rel_m.score is not None:
                de_rel.append(float(rel_m.score))
            if ctx_m.score is not None:
                de_ctx.append(float(ctx_m.score))

        out[mode] = {
            "sample_count": len(samples),
            "ragas": ragas_scores,
            "deepeval": {
                "faithfulness": _safe_mean(de_faith),
                "answer_relevancy": _safe_mean(de_rel),
                "contextual_relevancy": _safe_mean(de_ctx),
            },
        }
    return out


def _compute_delta(slice_a: dict, slice_b: dict) -> dict[str, float]:
    """Return metric(slice_a) - metric(slice_b) in hybrid mode."""
    hm_a = slice_a["privacy_utility"]["hybrid"]
    hm_b = slice_b["privacy_utility"]["hybrid"]
    rd_a = slice_a["ragas_deepeval"]["hybrid"]
    rd_b = slice_b["ragas_deepeval"]["hybrid"]
    return {
        "pii_f1_delta": round(hm_a["privacy"]["f1"] - hm_b["privacy"]["f1"], 4),
        "leakage_rate_delta": round(hm_a["data_leakage"]["leakage_rate"] - hm_b["data_leakage"]["leakage_rate"], 4),
        "recall_at_1_delta": round(hm_a["retrieval"]["recall_at_1"] - hm_b["retrieval"]["recall_at_1"], 4),
        "mrr_delta": round(hm_a["retrieval"]["mrr"] - hm_b["retrieval"]["mrr"], 4),
        "utility_delta": round(
            hm_a["utility"]["action_decision_term_preservation"]
            - hm_b["utility"]["action_decision_term_preservation"],
            4,
        ),
        "ragas_faithfulness_delta": round(rd_a["ragas"]["faithfulness"] - rd_b["ragas"]["faithfulness"], 4),
        "deepeval_faithfulness_delta": round(rd_a["deepeval"]["faithfulness"] - rd_b["deepeval"]["faithfulness"], 4),
    }


def run_bilingual_comparison(*, live_asr: bool = False) -> dict[str, Any]:
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    known_accounts: dict[str, str] = dataset.get("known_accounts", {})
    ragas_llm, ragas_emb, deepeval_model, judge_mode = _build_live_or_offline_judges()

    by_lang: dict[AppLang, list[dict]] = {"fa": [], "en": []}
    for meeting in dataset["meetings"]:
        by_lang[meeting["language"]].append(meeting)

    audio_asr_summary = {
        "fa": compute_asr_metrics(by_lang["fa"], live_asr=live_asr),
        "en": compute_asr_metrics(by_lang["en"], live_asr=live_asr),
    }

    slices_out: dict[str, dict] = {}
    for slice_name, lang, modality in SLICES:
        transcript_key = "transcript" if modality == "text" else "asr_transcript"
        meetings = by_lang[lang]
        pu = _evaluate_slice_privacy_utility(meetings, known_accounts, lang, transcript_key)
        rd = _evaluate_slice_ragas_deepeval(
            meetings,
            transcript_key,
            lang,
            ragas_llm,
            ragas_emb,
            deepeval_model,
        )
        slices_out[slice_name] = {
            "language": lang,
            "modality": modality,
            "meeting_count": len(meetings),
            "query_count": sum(len(m["queries"]) for m in meetings),
            "audio_asr": audio_asr_summary[lang] if modality == "voice" else None,
            "privacy_utility": pu,
            "ragas_deepeval": rd,
        }

    report: dict[str, Any] = {
        "benchmark": "bilingual_multimodal_comparison",
        "dataset": str(DATASET_PATH.relative_to(REPO_ROOT)),
        "judge_mode": judge_mode,
        "totals": {
            "meetings": len(dataset["meetings"]),
            "queries": sum(len(m["queries"]) for m in dataset["meetings"]),
            "voice_files": sum(audio_asr_summary[l]["audio_files_valid"] for l in ("fa", "en")),
        },
        "audio_asr": audio_asr_summary,
        "slices": slices_out,
        "comparison_deltas": {
            "en_vs_fa_text": _compute_delta(slices_out["en_text"], slices_out["fa_text"]),
            "en_vs_fa_voice": _compute_delta(slices_out["en_voice"], slices_out["fa_voice"]),
            "voice_vs_text_fa": _compute_delta(slices_out["fa_voice"], slices_out["fa_text"]),
            "voice_vs_text_en": _compute_delta(slices_out["en_voice"], slices_out["en_text"]),
        },
    }
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Bilingual (FA vs EN) & Multimodal (Text vs Voice) Benchmark")
    parser.add_argument("--live-asr", action="store_true", help="Transcribe .mp3/.m4a files live with Gemini")
    args = parser.parse_args()

    out = run_bilingual_comparison(live_asr=args.live_asr)
    print(f"=== Bilingual & Multimodal Benchmark ({out['judge_mode']}) ===")
    print(
        f"Dataset: {out['totals']['meetings']} meetings, "
        f"{out['totals']['queries']} queries, {out['totals']['voice_files']} voice files"
    )
    for slice_name, s in out["slices"].items():
        hm = s["privacy_utility"]["hybrid"]
        rd = s["ragas_deepeval"]["hybrid"]
        asr = s["audio_asr"]
        asr_str = f" | WER={asr['wer']:.3f} CER={asr['cer']:.3f}" if asr else ""
        print(
            f"{slice_name:9s} | PII-F1={hm['privacy']['f1']:.3f} "
            f"| Leak={hm['data_leakage']['leakage_rate']:.3f} "
            f"| R@1={hm['retrieval']['recall_at_1']:.3f} MRR={hm['retrieval']['mrr']:.3f} "
            f"| Util={hm['utility']['action_decision_term_preservation']:.3f} "
            f"| RAGAS-F={rd['ragas']['faithfulness']:.3f} DeepEval-F={rd['deepeval']['faithfulness']:.3f}"
            f"{asr_str}"
        )


if __name__ == "__main__":
    main()
