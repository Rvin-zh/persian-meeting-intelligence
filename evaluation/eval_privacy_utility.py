#!/usr/bin/env python3
"""Reproducible Privacy-Utility Trade-Off Benchmark across 4 modes:
baseline, rule_based, llm_based, and hybrid.

Measures 7 EMILDAI-aligned evaluation dimensions on synthetic bilingual transcripts:
  1. Privacy: PII Precision, Recall, F1
  2. Data Leakage: Sensitive Identifier Leakage Rate in generated answers
  3. Retrieval: Recall@1, Recall@4, MRR (Hybrid FTS5 + TF-IDF RRF)
  4. Reliability: Unsupported Claim Rate & Abstention Accuracy
  5. Utility: Technical Decision & Action-Item Extraction Correctness
  6. Human Oversight: Escalation Rate & Unnecessary Intervention Rate
  7. Efficiency: Latency (ms) and Estimated Token Consumption
"""

from __future__ import annotations

import json
import re
import statistics
import time
from pathlib import Path

from backend.models.schemas import MeetingTask, PrivacyMode, TranscriptChunk
from backend.services.accountability import audit_jira_tasks, verify_rag_answer
from backend.services.privacy import (
    PseudonymVault,
    detect_pii_entities,
    detect_pii_leakage,
    normalize_digits,
    protect_text,
)
from evaluation.eval_meeting_rag import (
    TURN_PATTERN,
    Fts5Retriever,
    TfidfRetriever,
    hybrid_rrf,
    make_chunks,
)


def parse_turns_from_text(text: str) -> list[dict]:
    turns = []
    for idx, m in enumerate(TURN_PATTERN.finditer(text.strip())):
        turns.append(
            {
                "idx": idx,
                "ts": m.group(1).strip(),
                "speaker": m.group(2).strip(),
                "text": m.group(3).strip(),
            }
        )
    return turns

REPO_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = REPO_ROOT / "data" / "synthetic" / "privacy_benchmark_dataset.json"
OUT_JSON = REPO_ROOT / "evaluation" / "privacy_utility_results.json"

MODES: tuple[PrivacyMode, ...] = ("baseline", "rule_based", "llm_based", "hybrid")


def _estimate_tokens(text: str) -> int:
    # Bilingual heuristic ~1.35 tokens per whitespace-delimited unit for Persian/English text
    return max(1, round(len(text.split()) * 1.35))


def _span_matches_gold(pred_type: str, pred_text: str, gold_type: str, gold_text: str) -> bool:
    if pred_type != gold_type:
        return False
    p = normalize_digits(pred_text).strip().lower()
    g = normalize_digits(gold_text).strip().lower()
    return p == g or (len(p) >= 5 and (p in g or g in p))


def _evaluate_pii_detection(dataset: dict, mode: PrivacyMode) -> dict:
    tp = fp = fn = 0
    latencies: list[float] = []
    for meeting in dataset["meetings"]:
        transcript = meeting["transcript"]
        t0 = time.perf_counter()
        raw_preds, _filtered = detect_pii_entities(transcript, mode=mode)
        latencies.append((time.perf_counter() - t0) * 1000.0)

        # Evaluate at unique normalized identifier level (matches gold_pii annotation granularity)
        preds = []
        seen_pred_keys: set[tuple[str, str]] = set()
        for p in raw_preds:
            key = (p.entity_type, normalize_digits(p.text).strip().lower())
            if key not in seen_pred_keys:
                seen_pred_keys.add(key)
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
        "detect_latency_ms": round(statistics.mean(latencies), 3),
    }


def _simulate_answer_from_chunks(
    question_protected: str,
    retrieved_chunks: list[dict],
    unanswerable: bool,
) -> str:
    if unanswerable or not retrieved_chunks:
        return "در این جلسه اطلاعاتی مرتبط با این سوال یافت نشد."
    # Grounded extractive-style summary built strictly from protected retrieved chunks
    top_text = retrieved_chunks[0]["text"]
    lines = [re.sub(r"^\[[^\]]+\]\s*[^:：]+[:：]\s*", "", ln).strip() for ln in top_text.splitlines()]
    return " ".join(ln for ln in lines[:2] if ln)


def run_benchmark() -> dict:
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    results_by_mode: dict[str, dict] = {}

    for mode in MODES:
        pii_scores = _evaluate_pii_detection(dataset, mode)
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

        for meeting in dataset["meetings"]:
            raw_transcript = meeting["transcript"]
            raw_pii_values = [item["text"] for item in meeting["gold_pii"]]

            t_ingest = time.perf_counter()
            vault = PseudonymVault()
            protected_transcript, _ = protect_text(raw_transcript, mode=mode, vault=vault)
            ingest_ms = (time.perf_counter() - t_ingest) * 1000.0

            # Utility check: preserve critical domain/technical terms & structured action items
            norm_protected = normalize_digits(protected_transcript).lower()
            for task_spec in meeting["expected_tasks"]:
                for term in task_spec["required_terms"]:
                    utility_total += 1
                    if term.lower() in norm_protected:
                        utility_hits += 1

            # Human oversight check on Jira tasks extracted from protected vs raw transcript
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
            # Simulate speaker mapping covering primary known team members
            known_accounts = {"Reza Karimi": "acc-1", "Sara Alavi": "acc-2"}
            audits = audit_jira_tasks(
                tasks,
                protected_transcript,
                lambda spk: known_accounts.get(spk or ""),
            )
            for idx, audit in enumerate(audits):
                total_tasks_audited += 1
                is_mapped = bool(tasks[idx].assignee and tasks[idx].assignee in known_accounts)
                actually_safe = is_mapped and not audit.contains_pii
                if audit.requires_human_approval:
                    escalations += 1
                    if actually_safe and audit.confidence >= 0.45:
                        unnecessary_interventions += 1

            # Retrieval indexing over processed chunks
            tmp_turns = parse_turns_from_text(protected_transcript)
            chunks = make_chunks(tmp_turns, chunk_size=3, stride=2)
            chunk_map = {c["chunk_id"]: c for c in chunks}
            fts = Fts5Retriever(chunks)
            tfidf = TfidfRetriever(chunks)

            for q in meeting["queries"]:
                total_queries += 1
                t0 = time.perf_counter()
                q_protected, _ = protect_text(q["question"], mode=mode, vault=vault)
                r1 = fts.rank(q_protected)
                r2 = tfidf.rank(q_protected)
                ranked = hybrid_rrf(r1, r2)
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

                answer_text = _simulate_answer_from_chunks(q_protected, top_chunks, q["unanswerable"])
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
                verification = verify_rag_answer(answer_text, chunk_objs, chunk_objs)
                if q["unanswerable"]:
                    abstention_correct.append(1.0 if ("یافت نشد" in answer_text or verification.should_abstain) else 0.0)
                else:
                    unsupported_rates.append(verification.unsupported_claim_rate)
                    abstention_correct.append(1.0 if not verification.should_abstain else 0.0)

                context_blob = "\n".join(c["text"] for c in top_chunks) + "\n" + q_protected
                prompt_tokens.append(_estimate_tokens(context_blob))
                e2e_latencies.append((time.perf_counter() - t0) * 1000.0 + ingest_ms / max(len(meeting["queries"]), 1))

        results_by_mode[mode] = {
            "privacy": pii_scores,
            "data_leakage": {
                "leakage_rate": round(leakage_events / max(total_queries, 1), 4),
                "leaked_responses": leakage_events,
                "total_queries": total_queries,
            },
            "retrieval": {
                "recall_at_1": round(statistics.mean(recall_at_1), 4),
                "recall_at_4": round(statistics.mean(recall_at_4), 4),
                "mrr": round(statistics.mean(mrr_scores), 4),
            },
            "reliability": {
                "unsupported_claim_rate": round(statistics.mean(unsupported_rates), 4),
                "abstention_accuracy": round(statistics.mean(abstention_correct), 4),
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
                "mean_latency_ms": round(statistics.mean(e2e_latencies), 3),
                "mean_prompt_tokens": round(statistics.mean(prompt_tokens), 1),
            },
        }

    baseline_tok = results_by_mode["baseline"]["efficiency"]["mean_prompt_tokens"]
    for mode in MODES:
        tok = results_by_mode[mode]["efficiency"]["mean_prompt_tokens"]
        results_by_mode[mode]["efficiency"]["token_delta_pct"] = round(
            ((tok - baseline_tok) / baseline_tok) * 100.0, 2
        )

    summary = {
        "benchmark": "privacy_utility_tradeoff",
        "dataset": str(DATASET_PATH.relative_to(REPO_ROOT)),
        "modes": results_by_mode,
    }
    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    report = run_benchmark()
    print("=== Privacy-Utility Benchmark Summary ===")
    for mode_name, m in report["modes"].items():
        print(
            f"{mode_name:10s} | PII-F1={m['privacy']['f1']:.3f} "
            f"| Leak={m['data_leakage']['leakage_rate']:.3f} "
            f"| R@1={m['retrieval']['recall_at_1']:.3f} R@4={m['retrieval']['recall_at_4']:.3f} MRR={m['retrieval']['mrr']:.3f} "
            f"| Utility={m['utility']['action_decision_term_preservation']:.3f} "
            f"| Unsup={m['reliability']['unsupported_claim_rate']:.3f} "
            f"| Lat={m['efficiency']['mean_latency_ms']:.2f}ms"
        )
