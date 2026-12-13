"""End-to-end verification tests for Privacy-Utility benchmark, RAGAS, and DeepEval harnesses."""

from __future__ import annotations

import json
from pathlib import Path

from evaluation.eval_privacy_utility import OUT_JSON as PRIVACY_OUT_JSON, run_benchmark
from evaluation.eval_ragas_deepeval import OUT_JSON as RAGAS_OUT_JSON, run_ragas_and_deepeval

REPO_ROOT = Path(__file__).resolve().parents[2]


class TestEvaluationHarnesses:
    def test_privacy_utility_benchmark_runs_and_compares_four_modes(self):
        summary = run_benchmark()
        modes = summary["modes"]
        assert set(modes.keys()) == {"baseline", "rule_based", "llm_based", "hybrid"}

        # Hybrid achieves zero raw leakage and higher F1 than naive llm_based/baseline
        assert modes["baseline"]["data_leakage"]["leakage_rate"] > 0.5
        assert modes["hybrid"]["data_leakage"]["leakage_rate"] == 0.0
        assert modes["hybrid"]["privacy"]["f1"] >= modes["rule_based"]["privacy"]["f1"]
        assert modes["hybrid"]["privacy"]["f1"] > modes["llm_based"]["privacy"]["f1"]
        assert modes["hybrid"]["retrieval"]["recall_at_4"] >= 0.90
        assert modes["hybrid"]["utility"]["action_decision_term_preservation"] == 1.0

        assert PRIVACY_OUT_JSON.exists()
        saved = json.loads(PRIVACY_OUT_JSON.read_text(encoding="utf-8"))
        assert saved["benchmark"] == "privacy_utility_tradeoff"

    def test_ragas_and_deepeval_pipeline_executes_end_to_end(self, tmp_path, monkeypatch):
        # Write temporary test output so full 15-sample evaluation JSON stays untouched
        tmp_out = tmp_path / "ragas_deepeval_smoke.json"
        monkeypatch.setattr("evaluation.eval_ragas_deepeval.OUT_JSON", tmp_out)

        res = run_ragas_and_deepeval(max_samples_per_mode=2)
        assert set(res["modes"].keys()) == {"baseline", "hybrid"}
        for mode_name in ("baseline", "hybrid"):
            m = res["modes"][mode_name]
            assert m["sample_count"] == 2
            assert 0.0 <= m["ragas"]["faithfulness"] <= 1.0
            assert 0.0 <= m["ragas"]["answer_relevancy"] <= 1.0
            assert 0.0 <= m["ragas"]["context_precision"] <= 1.0
            assert 0.0 <= m["ragas"]["context_recall"] <= 1.0
            assert 0.0 <= m["deepeval"]["faithfulness"] <= 1.0
            assert 0.0 <= m["deepeval"]["answer_relevancy"] <= 1.0
            assert 0.0 <= m["deepeval"]["contextual_relevancy"] <= 1.0
        assert res["modes"]["hybrid"]["pii_leakage_rate"] == 0.0
        assert tmp_out.exists()

        # Verify committed full 15-sample results file is also valid and populated
        full = json.loads(RAGAS_OUT_JSON.read_text(encoding="utf-8"))
        assert full["modes"]["hybrid"]["sample_count"] == 15
