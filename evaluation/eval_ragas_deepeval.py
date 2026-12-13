#!/usr/bin/env python3
"""Genuine RAGAS and DeepEval evaluation harness comparing Baseline vs Hybrid
privacy-aware RAG on Persian-English meeting transcripts.

Supports:
  1. Offline deterministic judge mode (default, zero external API calls required)
     using BaseRagasLLM / BaseRagasEmbeddings and DeepEvalBaseLLM subclasses.
  2. Live LLM-as-judge mode when GLASSLINE_LIVE_EVAL_JUDGE=1 and OPENAI_API_KEY
     (or OLLAMA_BASE_URL) is configured.
"""

from __future__ import annotations

import os

# Prevent external analytics/telemetry hangs during offline evaluation
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")

import asyncio
import hashlib
import json
import math
import re
import statistics
import time
import warnings
from pathlib import Path
from typing import Any

from langchain_core.outputs import Generation, LLMResult
from langchain_core.prompt_values import PromptValue
from ragas import EvaluationDataset, SingleTurnSample, evaluate as ragas_evaluate
from ragas.embeddings import BaseRagasEmbeddings
from ragas.llms import BaseRagasLLM
from ragas.run_config import RunConfig

with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    from ragas.metrics import ContextPrecision, ContextRecall, Faithfulness, ResponseRelevancy

from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
)
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase

from backend.models.schemas import PrivacyMode
from backend.services.accountability import _overlap_score
from backend.services.privacy import PseudonymVault, detect_pii_leakage, protect_text
from evaluation.eval_meeting_rag import Fts5Retriever, TfidfRetriever, hybrid_rrf, make_chunks
from evaluation.eval_privacy_utility import DATASET_PATH, _simulate_answer_from_chunks, parse_turns_from_text

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = REPO_ROOT / "evaluation" / "ragas_deepeval_results.json"


def _deterministic_embed(text: str, dims: int = 48) -> list[float]:
    vec = [0.0] * dims
    tokens = re.findall(r"[\w]+", (text or "").lower(), flags=re.UNICODE)
    if not tokens:
        vec[0] = 1.0
        return vec
    for tok in tokens:
        digest = hashlib.sha256(tok.encode("utf-8")).digest()
        bucket = digest[0] % dims
        sign = 1.0 if digest[1] % 2 == 0 else -1.0
        vec[bucket] += sign
        # Also hash char 3-grams for Persian morphological robustness
        for i in range(max(0, len(tok) - 2)):
            tri_d = hashlib.md5(tok[i : i + 3].encode("utf-8")).digest()
            vec[tri_d[0] % dims] += 0.35
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def _extract_sentences(text: str) -> list[str]:
    segs = [s.strip() for s in re.split(r"[.\n!؟?]+", text or "") if len(s.strip()) >= 6]
    return segs or ([text.strip()] if (text or "").strip() else ["No content"])


class OfflineRagasEmbeddings(BaseRagasEmbeddings):
    """Deterministic bilingual embedding model for RAGAS ResponseRelevancy."""

    def embed_query(self, text: str) -> list[float]:
        return _deterministic_embed(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [_deterministic_embed(t) for t in texts]

    async def aembed_query(self, text: str) -> list[float]:
        return _deterministic_embed(text)

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        return [_deterministic_embed(t) for t in texts]


def _extract_ragas_tail_input(prompt_text: str) -> dict[str, Any]:
    """Parse the actual JSON input payload after the few-shot examples in RAGAS PydanticPrompt."""
    marker = "Now perform the same with the following input"
    if marker not in prompt_text:
        return {}
    tail = prompt_text.rsplit(marker, 1)[-1]
    brace_idx = tail.find("{")
    if brace_idx < 0:
        return {}
    try:
        parsed, _ = json.JSONDecoder().raw_decode(tail[brace_idx:])
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def _judge_json_response(prompt_text: str, schema: Any = None) -> dict[str, Any]:
    """Produce schema-aligned structured JSON decisions based on bilingual overlap."""
    lower = prompt_text.lower()
    ragas_input = _extract_ragas_tail_input(prompt_text)

    # Extract context / answer / question cleanly from RAGAS JSON input when present,
    # else fall back to DeepEval prompt delimiters.
    if ragas_input:
        context_text = str(ragas_input.get("context") or "")
        answer_text = str(ragas_input.get("answer") or ragas_input.get("response") or "")
        question_text = str(ragas_input.get("question") or "")
    else:
        # DeepEval appends the live test case after the final few-shot `**` marker
        de_tail = prompt_text.rsplit("**", 1)[-1] if "**" in prompt_text else prompt_text
        section_stop = r"(?=\n(?:Input|Question|Actual Output|Context|Retrieval Context|Truths|Claims|Statements|Text|JSON):|\Z)"
        ctx_match = re.search(
            rf"(?:^|\n)(?:Context|Retrieval Context|Truths|Text):\s*(.*?){section_stop}",
            de_tail,
            re.IGNORECASE | re.DOTALL,
        )
        ans_match = re.search(
            rf"(?:^|\n)(?:Actual Output|Response|Answer|Statements|Claims):\s*(.*?){section_stop}",
            de_tail,
            re.IGNORECASE | re.DOTALL,
        )
        q_match = re.search(
            rf"(?:^|\n)(?:Input|Question):\s*(.*?){section_stop}",
            de_tail,
            re.IGNORECASE | re.DOTALL,
        )
        context_text = ctx_match.group(1).strip() if ctx_match else de_tail
        answer_text = ans_match.group(1).strip() if ans_match else de_tail
        question_text = q_match.group(1).strip() if q_match else answer_text[:120]

    # DeepEval direct schema-name dispatch (zero ambiguity)
    schema_name = getattr(schema, "__name__", "")
    if schema_name == "Truths":
        return {"truths": _extract_sentences(context_text)[:6]}
    if schema_name == "Claims":
        return {"claims": _extract_sentences(answer_text)[:6]}
    if schema_name == "Statements":
        return {"statements": _extract_sentences(answer_text)[:5]}
    if schema_name == "ContextualRelevancyVerdicts":
        items = _extract_sentences(context_text)[:6]
        verdicts = []
        for item in items:
            # Bidirectional overlap: check how much of the query is answered by this context sentence
            q_cov = _overlap_score(question_text, item)
            a_cov = _overlap_score(item, question_text)
            relevant = max(q_cov, a_cov) >= 0.14
            verdicts.append(
                {
                    "statement": item,
                    "verdict": "yes" if relevant else "no",
                    "reason": "Evaluated bilingual query-to-context coverage.",
                }
            )
        return {"verdicts": verdicts}
    if schema_name in {"Verdicts", "FaithfulnessVerdicts"}:
        items = _extract_sentences(answer_text)[:5]
        return {
            "verdicts": [
                {
                    "verdict": "yes" if _overlap_score(item, context_text) >= 0.14 else "no",
                    "reason": "Evaluated against retrieved context evidence.",
                }
                for item in items
            ]
        }
    if schema_name.endswith("ScoreReason"):
        return {"reason": "Computed deterministically via bilingual evidence verification."}

    # Explicit RAGAS PydanticPrompt instruction dispatch
    if "judge the faithfulness of a series of statements" in lower:
        stmts = ragas_input.get("statements") if isinstance(ragas_input.get("statements"), list) else _extract_sentences(answer_text)[:5]
        return {
            "statements": [
                {
                    "statement": str(st),
                    "reason": "Evaluated against retrieved transcript context.",
                    "verdict": 1 if _overlap_score(str(st), context_text) >= 0.14 else 0,
                }
                for st in stmts
            ]
        }

    if "given a question and an answer" in lower and "statements" in lower:
        return {"statements": _extract_sentences(answer_text)[:5]}

    if "noncommittal" in lower or "generate a question" in lower:
        resp_val = str(ragas_input.get("response") or answer_text)
        noncommittal = 1 if "یافت نشد" in resp_val else 0
        return {"question": (question_text or resp_val)[:120], "noncommittal": noncommittal}

    if "classifications" in lower or "attributed" in lower:
        target_text = answer_text or str(ragas_input.get("ground_truth") or "")
        segs = _extract_sentences(target_text)[:5]
        return {
            "classifications": [
                {
                    "statement": seg,
                    "reason": "Checked attribution against retrieved context.",
                    "attributed": 1 if _overlap_score(seg, context_text) >= 0.14 else 0,
                }
                for seg in segs
            ]
        }

    if "verdict" in lower and ("context" in lower or "reason" in lower):
        supported = (
            _overlap_score(question_text, context_text) >= 0.10
            or _overlap_score(answer_text, context_text) >= 0.14
        )
        return {
            "reason": "Retrieved context supports the target question and answer.",
            "verdict": 1 if supported else 0,
        }

    # Generic fallback
    if '"truths"' in prompt_text:
        return {"truths": _extract_sentences(context_text)[:6]}
    if '"claims"' in prompt_text:
        return {"claims": _extract_sentences(answer_text)[:6]}
    if '"statements"' in prompt_text:
        return {"statements": _extract_sentences(answer_text)[:5]}
    return {"reason": "Computed deterministically via bilingual evidence verification."}


class OfflineRagasLLM(BaseRagasLLM):
    """Deterministic BaseRagasLLM adapter executing RAGAS metrics without paid keys."""

    def generate_text(
        self,
        prompt: PromptValue,
        n: int = 1,
        temperature: float = 0.0,
        stop: list[str] | None = None,
        callbacks: Any = None,
    ) -> LLMResult:
        prompt_str = prompt.to_string() if hasattr(prompt, "to_string") else str(prompt)
        payload = json.dumps(_judge_json_response(prompt_str), ensure_ascii=False)
        return LLMResult(generations=[[Generation(text=payload)] * max(1, n)])

    async def agenerate_text(
        self,
        prompt: PromptValue,
        n: int = 1,
        temperature: float = 0.0,
        stop: list[str] | None = None,
        callbacks: Any = None,
    ) -> LLMResult:
        return self.generate_text(prompt, n=n, temperature=temperature, stop=stop, callbacks=callbacks)

    def is_finished(self, response: LLMResult) -> bool:
        return True


class OfflineDeepEvalModel(DeepEvalBaseLLM):
    """Deterministic DeepEvalBaseLLM adapter running DeepEval metrics locally."""

    def __init__(self) -> None:
        self._model_name = "offline-bilingual-rubric-judge"

    def load_model(self) -> Any:
        return self._model_name

    def get_model_name(self) -> str:
        return self._model_name

    def supports_structured_outputs(self) -> bool:
        return True

    def generate(self, prompt: str, schema: Any = None) -> Any:
        data = _judge_json_response(prompt, schema=schema)
        if schema is not None and hasattr(schema, "model_validate"):
            return schema.model_validate(data)
        return json.dumps(data, ensure_ascii=False)

    async def a_generate(self, prompt: str, schema: Any = None) -> Any:
        return self.generate(prompt, schema=schema)


def _prepare_samples_for_mode(dataset: dict, mode: PrivacyMode) -> list[dict]:
    samples: list[dict] = []
    for meeting in dataset["meetings"]:
        vault = PseudonymVault()
        raw_pii = [g["text"] for g in meeting["gold_pii"]]
        protected_transcript, _ = protect_text(meeting["transcript"], mode=mode, vault=vault)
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
            answer = _simulate_answer_from_chunks(
                q_protected,
                [{"text": t} for t in top_contexts],
                False,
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


def _build_live_or_offline_judges():
    use_live = os.getenv("GLASSLINE_LIVE_EVAL_JUDGE", "0") == "1"
    if use_live and os.getenv("OPENAI_API_KEY"):
        from langchain_openai import ChatOpenAI, OpenAIEmbeddings
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper

        ragas_llm = LangchainLLMWrapper(ChatOpenAI(model="gpt-4o-mini", temperature=0))
        ragas_emb = LangchainEmbeddingsWrapper(OpenAIEmbeddings())
        deepeval_model: Any = "gpt-4o-mini"
        return ragas_llm, ragas_emb, deepeval_model, "live-openai"

    return (
        OfflineRagasLLM(),
        OfflineRagasEmbeddings(),
        OfflineDeepEvalModel(),
        "offline-deterministic-judge",
    )


def _safe_mean(values: list[float]) -> float:
    valid = [float(v) for v in values if v is not None and not math.isnan(float(v))]
    return round(statistics.mean(valid), 4) if valid else 0.0


def run_ragas_and_deepeval(max_samples_per_mode: int | None = None) -> dict:
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    ragas_llm, ragas_emb, deepeval_model, judge_mode = _build_live_or_offline_judges()

    summary: dict[str, Any] = {
        "benchmark": "ragas_and_deepeval",
        "judge_mode": judge_mode,
        "dataset": str(DATASET_PATH.relative_to(REPO_ROOT)),
        "modes": {},
    }

    for mode in ("baseline", "hybrid"):
        t0 = time.perf_counter()
        raw_samples = _prepare_samples_for_mode(dataset, mode=mode)
        if max_samples_per_mode:
            raw_samples = raw_samples[:max_samples_per_mode]

        # 1. Execute real RAGAS EvaluationDataset pipeline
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
                    for s in raw_samples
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

        # 2. Execute real DeepEval Metrics pipeline
        de_faith_scores: list[float] = []
        de_rel_scores: list[float] = []
        de_ctx_scores: list[float] = []

        faith_metric = FaithfulnessMetric(threshold=0.5, model=deepeval_model, async_mode=False, include_reason=False)
        rel_metric = AnswerRelevancyMetric(threshold=0.5, model=deepeval_model, async_mode=False, include_reason=False)
        ctx_metric = ContextualRelevancyMetric(threshold=0.5, model=deepeval_model, async_mode=False, include_reason=False)

        for s in raw_samples:
            tc = LLMTestCase(
                input=s["user_input"],
                actual_output=s["response"],
                expected_output=s["reference"],
                retrieval_context=s["retrieved_contexts"],
            )
            faith_metric.measure(tc)
            rel_metric.measure(tc)
            ctx_metric.measure(tc)
            if faith_metric.score is not None:
                de_faith_scores.append(float(faith_metric.score))
            if rel_metric.score is not None:
                de_rel_scores.append(float(rel_metric.score))
            if ctx_metric.score is not None:
                de_ctx_scores.append(float(ctx_metric.score))

        leak_rate = round(
            sum(1 for s in raw_samples if s["leaked_pii"] > 0) / max(len(raw_samples), 1),
            4,
        )

        summary["modes"][mode] = {
            "sample_count": len(raw_samples),
            "pii_leakage_rate": leak_rate,
            "ragas": ragas_scores,
            "deepeval": {
                "faithfulness": _safe_mean(de_faith_scores),
                "answer_relevancy": _safe_mean(de_rel_scores),
                "contextual_relevancy": _safe_mean(de_ctx_scores),
            },
            "eval_duration_sec": round(time.perf_counter() - t0, 3),
        }

    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    out = run_ragas_and_deepeval()
    print(f"=== RAGAS + DeepEval Summary ({out['judge_mode']}) ===")
    for mode_name, vals in out["modes"].items():
        print(
            f"{mode_name:10s} | n={vals['sample_count']} | Leak={vals['pii_leakage_rate']:.3f} "
            f"| RAGAS(F={vals['ragas']['faithfulness']:.3f}, Rel={vals['ragas']['answer_relevancy']:.3f}, "
            f"CP={vals['ragas']['context_precision']:.3f}, CR={vals['ragas']['context_recall']:.3f}) "
            f"| DeepEval(F={vals['deepeval']['faithfulness']:.3f}, Rel={vals['deepeval']['answer_relevancy']:.3f}, "
            f"Ctx={vals['deepeval']['contextual_relevancy']:.3f})"
        )
