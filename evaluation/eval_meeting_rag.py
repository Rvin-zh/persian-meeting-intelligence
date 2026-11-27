#!/usr/bin/env python3
"""Reproducible offline evaluation benchmark for Persian Meeting Intelligence.

Runs directly over the 3 synthetic bilingual transcripts in
data/synthetic/ (151 total turns)
and evaluates:
  1. Chunking (fixed 4-turn vs overlapping 4-turn stride-2) x Retrieval
     (SQLite FTS5 BM25, Word+Char TF-IDF Cosine, Hybrid RRF) on 30 annotated
     bilingual queries (Recall@1, Recall@4, MRR@4, boundary-split rate, latency).
  2. Small-talk pre-filter accuracy/precision/recall from backend/agents/rag.py
     on 24 bilingual utterances (12 small-talk, 12 terse meeting queries).
"""

import json
import math
import re
import sqlite3
import statistics
import time
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SYNTH_DIR = REPO_ROOT / "data" / "synthetic"
OUT_JSON = Path(__file__).resolve().parent / "eval_results.json"

# Exact regexes from backend/services/transcript.py and backend/agents/rag.py
TURN_PATTERN = re.compile(r"^\[([^\]]+)\]\s*([^:：]+)[:：]\s*(.+)$", re.MULTILINE)
SMALL_TALK_RE = re.compile(
    r"^[\s!?.,]*("
    r"سلام|درود|صبح بخیر|عصر بخیر|hello|hi|hey|howdy|"
    r"thanks|thank you|thx|ممنون|متشکرم|مرسی|"
    r"خداحافظ|bye|goodbye|"
    r"چطوری|چطورید|خوبی|how are you"
    r")[\s!?.,]*$",
    re.IGNORECASE | re.UNICODE,
)


def is_small_talk(question: str) -> bool:
    q = question.strip()
    if not q:
        return True
    if SMALL_TALK_RE.match(q):
        return True
    if len(q) <= 12 and "?" not in q and "؟" not in q:
        return True
    return False


def parse_turns(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    turns = []
    for idx, m in enumerate(TURN_PATTERN.finditer(text.strip())):
        turns.append({
            "idx": idx,
            "ts": m.group(1).strip(),
            "speaker": m.group(2).strip(),
            "text": m.group(3).strip(),
        })
    return turns


def make_chunks(turns: list[dict], chunk_size: int = 4, stride: int = 4) -> list[dict]:
    chunks = []
    start = 0
    while start < len(turns):
        group = turns[start : start + chunk_size]
        if not group:
            break
        lines = [f"[{t['ts']}] {t['speaker']}: {t['text']}" for t in group]
        chunks.append({
            "chunk_id": f"c{len(chunks)}",
            "turn_indices": [t["idx"] for t in group],
            "text": "\n".join(lines),
        })
        if start + chunk_size >= len(turns):
            break
        start += stride
    return chunks


def normalize_text(s: str) -> str:
    # Normalize Arabic/Persian Yeh & Kaf and ZWNJ for lexical tokenization
    s = s.replace("\u200c", " ").replace("ي", "ی").replace("ك", "ک")
    return s.lower()


def extract_features(text: str) -> Counter:
    norm = normalize_text(text)
    words = re.findall(r"[\w]+", norm, flags=re.UNICODE)
    feats = Counter()
    for w in words:
        feats[f"w:{w}"] += 1.0
        if len(w) >= 4:
            for i in range(len(w) - 2):
                feats[f"c3:{w[i:i+3]}"] += 0.35
    return feats


class TfidfRetriever:
    def __init__(self, chunks: list[dict]) -> None:
        self.chunks = chunks
        doc_feats = [extract_features(c["text"]) for c in chunks]
        df = Counter()
        for f in doc_feats:
            for k in f:
                df[k] += 1
        n = max(len(chunks), 1)
        self.idf = {k: math.log((n + 1) / (v + 1)) + 1.0 for k, v in df.items()}
        self.doc_vecs = []
        self.doc_norms = []
        for f in doc_feats:
            vec = {k: tf * self.idf[k] for k, tf in f.items()}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            self.doc_vecs.append(vec)
            self.doc_norms.append(norm)

    def rank(self, query: str) -> list[tuple[str, float]]:
        qf = extract_features(query)
        qvec = {k: tf * self.idf.get(k, 1.0) for k, tf in qf.items() if k in self.idf}
        qnorm = math.sqrt(sum(v * v for v in qvec.values())) or 1.0
        scores = []
        for c, dvec, dnorm in zip(self.chunks, self.doc_vecs, self.doc_norms):
            dot = sum(val * dvec.get(k, 0.0) for k, val in qvec.items())
            scores.append((c["chunk_id"], dot / (qnorm * dnorm)))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores


class Fts5Retriever:
    """SQLite FTS5 BM25 retriever mirroring backend/services/database.py unicode61."""

    def __init__(self, chunks: list[dict]) -> None:
        self.chunks = chunks
        self.conn = sqlite3.connect(":memory:")
        self.conn.execute(
            "CREATE VIRTUAL TABLE chunks_fts USING fts5(chunk_id UNINDEXED, body, tokenize='unicode61')"
        )
        for c in chunks:
            self.conn.execute(
                "INSERT INTO chunks_fts(chunk_id, body) VALUES (?, ?)",
                (c["chunk_id"], normalize_text(c["text"])),
            )
        self.conn.commit()

    def rank(self, query: str) -> list[tuple[str, float]]:
        tokens = re.findall(r"[\w]+", normalize_text(query), flags=re.UNICODE)
        tokens = [t for t in tokens if len(t) >= 2]
        if not tokens:
            return [(c["chunk_id"], 0.0) for c in self.chunks]
        fts_q = " OR ".join(f'"{t}"' for t in tokens)
        rows = self.conn.execute(
            "SELECT chunk_id, -bm25(chunks_fts) AS score FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY score DESC",
            (fts_q,),
        ).fetchall()
        found = {cid: float(sc) for cid, sc in rows}
        ranked = [(cid, sc) for cid, sc in rows]
        for c in self.chunks:
            if c["chunk_id"] not in found:
                ranked.append((c["chunk_id"], 0.0))
        return ranked


def hybrid_rrf(r1: list[tuple[str, float]], r2: list[tuple[str, float]], k: int = 60) -> list[tuple[str, float]]:
    scores = Counter()
    for rank_idx, (cid, sc) in enumerate(r1, 1):
        if sc > 0:
            scores[cid] += 1.0 / (k + rank_idx)
    for rank_idx, (cid, sc) in enumerate(r2, 1):
        if sc > 0:
            scores[cid] += 1.0 / (k + rank_idx)
    all_cids = [cid for cid, _ in r1]
    ranked = sorted(all_cids, key=lambda cid: scores.get(cid, 0.0), reverse=True)
    return [(cid, scores.get(cid, 0.0)) for cid in ranked]


# 30 annotated bilingual queries (10 per meeting) grounded in exact 0-based turn indices
QUERIES = [
    # meeting-01-scrum.txt (41 turns: 0..40)
    ("meeting-01-scrum.txt", "دلیل خطای 401 در refresh token چیست؟", [5, 6]),
    ("meeting-01-scrum.txt", "تا چه ساعتی باید auth سبز شود تا release پنجشنبه انجام شود؟", [13]),
    ("meeting-01-scrum.txt", "باگ refresh token به کدام issue در Jira لینک می‌شود؟", [19]),
    ("meeting-01-scrum.txt", "latency endpoint تحلیل جلسه روی staging چقدر است؟", [2, 21]),
    ("meeting-01-scrum.txt", "تصمیم درباره نمایش خطای Gemini 403 billing چیست؟", [27, 28, 29, 30]),
    ("meeting-01-scrum.txt", "مسئول اضافه کردن dashboard برای latency و 401 کیست؟", [16]),
    ("meeting-01-scrum.txt", "آیا project key جیرا همان KAN می‌ماند؟", [17, 18]),
    ("meeting-01-scrum.txt", "تصمیم تیم درباره feature voice برای release چیست؟", [35, 36, 37]),
    ("meeting-01-scrum.txt", "چند ساعت برای smoke test احراز هویت سارا لازم است؟", [11]),
    ("meeting-01-scrum.txt", "چه پیامی برای loading طولانی تحلیل با Gemini پیشنهاد شد؟", [24, 25]),
    # meeting-02-planning.txt (49 turns: 0..48)
    ("meeting-02-planning.txt", "امیر چه دیتابیس‌هایی برای پایه storage پیشنهاد داد؟", [1]),
    ("meeting-02-planning.txt", "موارد مصوب Sprint 2 شامل چه قابلیت‌هایی است؟", [9]),
    ("meeting-02-planning.txt", "معیار پذیرش سرعت جستجو در Sprint 2 چیست؟", [16]),
    ("meeting-02-planning.txt", "چطور speaker به Jira accountId نگاشت می‌شود؟", [18, 19]),
    ("meeting-02-planning.txt", "در صورت نبود assignee map هنگام ساخت issue چه باید بشود؟", [21]),
    ("meeting-02-planning.txt", "endpoint صفحه tasks dashboard چیست و چه پارامتری دارد؟", [23, 24]),
    ("meeting-02-planning.txt", "لحن facilitation agent برای راهنمای جلسه چطور باید باشد؟", [29, 30]),
    ("meeting-02-planning.txt", "alignment_agent آینده برای مقایسه با SOW چه وضعیت‌هایی برمی‌گرداند؟", [37]),
    ("meeting-02-planning.txt", "تصمیم درباره اولویت و RBAC برای sentiment analysis چیست؟", [40, 41, 42]),
    ("meeting-02-planning.txt", "مریم در جمع‌بندی Sprint 3 چه مواردی را تایید کرد؟", [22, 47]),
    # meeting-03-review.txt (61 turns: 0..60)
    ("meeting-03-review.txt", "velocity اسپرینت گذشته چند point بود و کدام storyها ناتمام ماندند؟", [6]),
    ("meeting-03-review.txt", "فاطمه دلیل اصلی citation bug را چه اعلام کرد؟", [8]),
    ("meeting-03-review.txt", "تصمیم حسین درباره نمایش top citation با similarity چیست؟", [12]),
    ("meeting-03-review.txt", "آیا اتصال به Confluence در SOW فعلی قرار دارد؟", [4, 19, 20]),
    ("meeting-03-review.txt", "آرمان چه legal disclaimerی برای گزارش قرارداد لازم دانست؟", [27]),
    ("meeting-03-review.txt", "پیشنهاد timebox حسین برای جلسه بعدی چند دقیقه برای هر بخش است؟", [35]),
    ("meeting-03-review.txt", "در health endpoint وضعیت API key چطور باید نمایش داده شود؟", [44, 45]),
    ("meeting-03-review.txt", "تصمیم تیم درباره تعداد retry در Gemini timeout چیست؟", [49, 50]),
    ("meeting-03-review.txt", "شرط برگزاری demo جمعه در تصمیم نهایی چیست؟", [59]),
    ("meeting-03-review.txt", "کامبیز پیشنهاد کرد نام sentiment analysis برای فروش چه باشد؟", [40]),
]

# 24 small-talk filter test utterances (12 true small-talk, 12 real terse meeting questions)
SMALL_TALK_CASES = [
    ("سلام", True),
    ("صبح بخیر!", True),
    ("مرسی", True),
    ("ممنون.", True),
    ("خداحافظ", True),
    ("چطوری؟", True),
    ("hello", True),
    ("thanks!", True),
    ("bye", True),
    ("how are you?", True),
    ("درود", True),
    ("متشکرم", True),
    # Real terse meeting queries (should be False = NOT small talk!)
    ("KAN-42؟", False),
    ("وضعیت Jira", False),
    ("تصمیم نهایی", False),
    ("SOW چیست؟", False),
    ("خطای 403", False),
    ("latency؟", False),
    ("Sprint 2", False),
    ("مسئول auth کیست؟", False),
    ("دمو جمعه", False),
    ("RBAC status", False),
    ("velocity؟", False),
    ("Confluence", False),
]


def evaluate() -> dict:
    meetings = {p.name: parse_turns(p) for p in sorted(SYNTH_DIR.glob("*.txt"))}
    total_turns = sum(len(v) for v in meetings.values())

    configs = [
        ("fixed_4_stride_4", 4, 4),
        ("overlap_4_stride_2", 4, 2),
    ]

    retrieval_results = {}
    for cfg_name, csize, stride in configs:
        chunk_map = {m: make_chunks(turns, csize, stride) for m, turns in meetings.items()}
        fts_map = {m: Fts5Retriever(ch) for m, ch in chunk_map.items()}
        tfidf_map = {m: TfidfRetriever(ch) for m, ch in chunk_map.items()}

        # Check multi-turn span boundary split rate
        multi_turn_queries = [q for q in QUERIES if len(q[2]) >= 2]
        intact_spans = 0
        for m, _q, gold_turns in multi_turn_queries:
            gold_set = set(gold_turns)
            if any(gold_set.issubset(set(c["turn_indices"])) for c in chunk_map[m]):
                intact_spans += 1
        span_intact_rate = intact_spans / len(multi_turn_queries)

        method_metrics = {}
        for method in ["fts5_bm25", "tfidf_word_char", "hybrid_rrf"]:
            r1 = 0
            r4 = 0
            rr_sum = 0.0
            latencies_ms = []
            for m, query, gold_turns in QUERIES:
                gold_set = set(gold_turns)
                c_by_id = {c["chunk_id"]: set(c["turn_indices"]) for c in chunk_map[m]}
                t0 = time.perf_counter()
                if method == "fts5_bm25":
                    ranked = fts_map[m].rank(query)
                elif method == "tfidf_word_char":
                    ranked = tfidf_map[m].rank(query)
                else:
                    ranked = hybrid_rrf(fts_map[m].rank(query), tfidf_map[m].rank(query))
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)

                top4 = [cid for cid, _ in ranked[:4]]
                hit_rank = None
                for rank_pos, cid in enumerate(top4, 1):
                    if c_by_id[cid] & gold_set:
                        hit_rank = rank_pos
                        break
                if hit_rank == 1:
                    r1 += 1
                if hit_rank is not None:
                    r4 += 1
                    rr_sum += 1.0 / hit_rank

            n = len(QUERIES)
            method_metrics[method] = {
                "recall_at_1": round(r1 / n, 4),
                "recall_at_4": round(r4 / n, 4),
                "mrr_at_4": round(rr_sum / n, 4),
                "hits_at_1": r1,
                "hits_at_4": r4,
                "total_queries": n,
                "median_latency_ms": round(statistics.median(latencies_ms), 3),
            }

        retrieval_results[cfg_name] = {
            "total_chunks": sum(len(v) for v in chunk_map.values()),
            "multi_turn_queries": len(multi_turn_queries),
            "full_span_intact": intact_spans,
            "full_span_intact_rate": round(span_intact_rate, 4),
            "methods": method_metrics,
        }

    # Experiment 2: small-talk pre-filter
    tp = fp = tn = fn = 0
    false_positives = []
    for text, gold_is_small_talk in SMALL_TALK_CASES:
        pred = is_small_talk(text)
        if pred and gold_is_small_talk:
            tp += 1
        elif pred and not gold_is_small_talk:
            fp += 1
            false_positives.append(text)
        elif not pred and not gold_is_small_talk:
            tn += 1
        else:
            fn += 1

    small_talk_results = {
        "total_cases": len(SMALL_TALK_CASES),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": round((tp + tn) / len(SMALL_TALK_CASES), 4),
        "precision": round(tp / (tp + fp), 4) if (tp + fp) else 0.0,
        "recall": round(tp / (tp + fn), 4) if (tp + fn) else 0.0,
        "false_positives_on_terse_queries": false_positives,
    }

    summary = {
        "corpus": {
            "meetings": len(meetings),
            "total_turns": total_turns,
            "annotated_queries": len(QUERIES),
        },
        "retrieval": retrieval_results,
        "small_talk_filter": small_talk_results,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


if __name__ == "__main__":
    evaluate()
