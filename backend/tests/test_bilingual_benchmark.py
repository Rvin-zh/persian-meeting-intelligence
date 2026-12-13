"""Tests for bilingual audio transcription, international PII detection,
voice test case assets, and the 4-slice bilingual/multimodal benchmark.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from backend.main import app
from backend.services.audio_transcribe import (
    resolve_audio_mime,
    select_transcribe_prompt,
    validate_audio_payload,
)
from backend.services.privacy import detect_pii_entities, protect_text
from evaluation.eval_bilingual_comparison import DATASET_PATH, REPO_ROOT, run_bilingual_comparison


class TestBilingualAudioAndInternationalPii:
    def test_select_transcribe_prompt_fa_vs_en(self):
        fa_prompt = select_transcribe_prompt("fa")
        en_prompt = select_transcribe_prompt("en")
        assert "Persian (Farsi)" in fa_prompt
        assert "transcribe it in English" in en_prompt
        assert "Speaker 1, Speaker 2" in en_prompt

    def test_transcribe_endpoint_forwards_lang(self):
        captured: dict = {}

        async def _fake_transcribe(data: bytes, *, filename=None, content_type=None, lang="fa"):
            captured["lang"] = lang
            captured["filename"] = filename
            captured["size"] = len(data)
            return "[00:01] Alice Bennett: Release check is green."

        with patch("backend.main.GOOGLE_API_KEY", "dummy-key"), patch(
            "backend.main.transcribe_audio", new=AsyncMock(side_effect=_fake_transcribe)
        ):
            with TestClient(app) as client:
                res = client.post(
                    "/api/transcribe?lang=en",
                    files={"file": ("sample.m4a", b"fake-audio-bytes", "audio/mp4")},
                )
        assert res.status_code == 200
        assert captured == {"lang": "en", "filename": "sample.m4a", "size": 16}
        assert "Alice Bennett" in res.json()["transcript"]

    def test_international_iban_phone_address_and_fp_filtering(self):
        text = (
            "[10:00] Alice Bennett: Team Decision and Disaster Recovery review. "
            "Wire settlement to IBAN DE89370400440532013000 or call +1-415-555-0192 "
            "or +49 30 901820 at 742 Evergreen Terrace, Suite 4B under KAN-402."
        )
        entities, filtered = detect_pii_entities(text, mode="hybrid")
        by_type = {e.entity_type: e.text for e in entities}
        assert "Alice Bennett" in [e.text for e in entities if e.entity_type == "PERSON"]
        assert by_type.get("IBAN") == "DE89370400440532013000"
        assert "ADDRESS" in by_type and "742 Evergreen Terrace" in by_type["ADDRESS"]
        phones = {e.text for e in entities if e.entity_type == "PHONE"}
        assert "+1-415-555-0192" in phones
        assert "+49 30 901820" in phones
        # Engineering terms & capitalized phrase traps must not be masked
        assert "Team Decision" not in {e.text for e in entities}
        assert "Disaster Recovery" not in {e.text for e in entities}
        assert filtered >= 1

        protected, report = protect_text(text, mode="hybrid")
        assert "DE89370400440532013000" not in protected
        assert "742 Evergreen Terrace" not in protected
        assert "KAN-402" in protected
        assert report.entities_masked >= 5


class TestBilingualMultimodalBenchmark:
    def test_all_10_voice_files_exist_and_validate(self):
        dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
        meetings = dataset["meetings"]
        assert len(meetings) == 10
        assert sum(1 for m in meetings if m["language"] == "fa") == 5
        assert sum(1 for m in meetings if m["language"] == "en") == 5
        assert sum(len(m["queries"]) for m in meetings) == 60

        for m in meetings:
            audio_path: Path = REPO_ROOT / m["audio_file"]
            assert audio_path.exists(), f"Missing audio test file: {audio_path}"
            data = audio_path.read_bytes()
            mime = resolve_audio_mime(audio_path.name, None, lang=m["language"])
            validate_audio_payload(data, mime, lang=m["language"])

    def test_four_slice_comparison_runner_and_zero_hybrid_leakage(self):
        report = run_bilingual_comparison(live_asr=False)
        assert report["totals"] == {"meetings": 10, "queries": 60, "voice_files": 10}
        assert set(report["slices"].keys()) == {"fa_text", "fa_voice", "en_text", "en_voice"}
        assert report["audio_asr"]["fa"]["audio_files_valid"] == 5
        assert report["audio_asr"]["en"]["audio_files_valid"] == 5
        assert report["audio_asr"]["fa"]["wer"] > 0.0
        assert report["audio_asr"]["en"]["wer"] > 0.0

        for slice_name, sl in report["slices"].items():
            hybrid = sl["privacy_utility"]["hybrid"]
            assert hybrid["data_leakage"]["leakage_rate"] == 0.0, slice_name
            assert hybrid["privacy"]["f1"] >= 0.85, slice_name
            rd_hybrid = sl["ragas_deepeval"]["hybrid"]
            assert rd_hybrid["sample_count"] == 25
            assert rd_hybrid["ragas"]["faithfulness"] == 1.0
            assert rd_hybrid["deepeval"]["faithfulness"] == 1.0
