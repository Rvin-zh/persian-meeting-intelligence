"""End-to-end verification tests for Step 2: Persian-English privacy & pseudonymisation."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.models.schemas import ChunkCitation, RagAnswer
from backend.services.privacy import (
    PseudonymVault,
    detect_pii_leakage,
    is_valid_iran_national_id,
    protect_text,
)
from backend.tests.conftest import SAMPLE_ANALYSIS


PII_TRANSCRIPT = (
    "[۰۹:۰۰] مهندس علی رضایی: سلام، لطفاً گزارش خطای ۴۰۱ سرویس KAN-42 با latency 280ms را بررسی کنید.\n"
    "[۰۹:۰۱] خانم سارا محمدی: شماره موبایل ۰۹۱۲۳۴۵۶۷۸۹ و ایمیل sara.mohammadi@example.ir "
    "و کد ملی 0084575948 و شماره شبا IR062960000000100324200001 برای هماهنگی ثبت شد.\n"
    "[۰۹:۰۲] Reza Karimi: سرور در خیابان ولیعصر، کوچه بهار، پلاک ۱۲ با کلید sk-proj-TestSecretKey123456 است.\n"
)


class TestPersianEnglishPiiDetection:
    def test_national_id_checksum_and_digit_normalization(self):
        assert is_valid_iran_national_id("0084575948") is True
        assert is_valid_iran_national_id("۰۰۸۴۵۷۵۹۴۸") is True
        assert is_valid_iran_national_id("1111111111") is False
        assert is_valid_iran_national_id("1234567890") is False

    def test_hybrid_filters_technical_false_positives_and_pseudonymises_pii(self):
        vault = PseudonymVault()
        protected, report = protect_text(PII_TRANSCRIPT, mode="hybrid", vault=vault)

        # Sensitive identifiers must be replaced by reversible placeholders
        assert "۰۹۱۲۳۴۵۶۷۸۹" not in protected
        assert "sara.mohammadi@example.ir" not in protected
        assert "0084575948" not in protected
        assert "IR062960000000100324200001" not in protected
        assert "sk-proj-TestSecretKey123456" not in protected

        # Technical identifiers must remain readable for RAG utility
        assert "KAN-42" in protected
        assert "280ms" in protected
        assert "۴۰۱" in protected or "401" in protected

        assert report.entities_detected >= 6
        assert report.entity_counts.get("PHONE", 0) == 1
        assert report.entity_counts.get("EMAIL", 0) == 1
        assert report.entity_counts.get("NATIONAL_ID", 0) == 1
        assert report.entity_counts.get("IBAN", 0) == 1
        assert report.entity_counts.get("API_KEY", 0) == 1

        # Vault can rehydrate cleanly
        assert "sara.mohammadi@example.ir" in vault.rehydrate(protected)
        leak_count, _ = detect_pii_leakage(protected, vault.raw_values())
        assert leak_count == 0


class TestPrivacyEndpointsE2E:
    @pytest.fixture
    def client(self, meeting_store, vector_store, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr("backend.main.meeting_store", meeting_store)
        monkeypatch.setattr("backend.main.vector_store", vector_store)
        return TestClient(app)

    def test_privacy_scan_endpoint(self, client: TestClient):
        res = client.post(
            "/api/privacy/scan",
            json={"text": PII_TRANSCRIPT, "mode": "hybrid"},
        )
        assert res.status_code == 200
        data = res.json()
        assert data["mode"] == "hybrid"
        assert "sara.mohammadi@example.ir" not in data["protected_text"]
        assert "KAN-42" in data["protected_text"]
        assert data["report"]["entities_masked"] >= 6

    def test_ingest_and_rag_protect_llm_prompts_e2e(
        self, client: TestClient, meeting_store
    ):
        captured_prompts: list[str] = []

        async def fake_analyze(transcript: str, _meeting_type: str = "general"):
            captured_prompts.append(transcript)
            return SAMPLE_ANALYSIS

        mock_rag_output = RagAnswer(
            answer="طبق گزارش، خطای 401 در KAN-42 با latency 280ms توسط <PERSON_1> پیگیری می‌شود.",
            sources=[
                ChunkCitation(
                    chunk_id="c0",
                    speaker="مهندس علی رضایی",
                    excerpt="خطای ۴۰۱ سرویس KAN-42",
                )
            ],
            used_meeting_context=True,
        )
        mock_rag_result = MagicMock()
        mock_rag_result.output = mock_rag_output

        with (
            patch("backend.services.ingest.analyze_transcript", side_effect=fake_analyze),
            patch(
                "backend.agents.rag.rag_agent.run",
                new=AsyncMock(return_value=mock_rag_result),
            ) as mock_rag_run,
        ):
            created = client.post(
                "/api/meetings",
                json={
                    "transcript": PII_TRANSCRIPT,
                    "title": "جلسه محرمانه",
                    "privacy_mode": "hybrid",
                },
            )
            assert created.status_code == 200
            meeting_data = created.json()
            meeting_id = meeting_data["id"]

            # Prompt sent to external LLM during ingest must not contain raw PII
            assert len(captured_prompts) == 1
            assert "0084575948" not in captured_prompts[0]
            assert "IR062960000000100324200001" not in captured_prompts[0]
            assert "KAN-42" in captured_prompts[0]
            assert meeting_data["privacy_report"]["entities_masked"] >= 6

            # Stored meeting persists privacy_report in SQLite
            fetched = client.get(f"/api/meetings/{meeting_id}")
            assert fetched.status_code == 200
            assert fetched.json()["privacy_report"]["entities_masked"] >= 6

            # Ask RAG with sensitive identifier in query -> protected before external LLM
            ask_res = client.post(
                f"/api/meetings/{meeting_id}/ask",
                json={
                    "question": "شماره ۰۹۱۲۳۴۵۶۷۸۹ در مورد KAN-42 چه گفت؟",
                    "privacy_mode": "hybrid",
                },
            )
            assert ask_res.status_code == 200
            ask_payload = ask_res.json()
            rag_prompt_sent = mock_rag_run.call_args[0][0]
            assert "۰۹۱۲۳۴۵۶۷۸۹" not in rag_prompt_sent
            assert "KAN-42" in rag_prompt_sent
            assert ask_payload["privacy_report"]["leakage_count"] == 0
