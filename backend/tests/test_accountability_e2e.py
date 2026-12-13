"""End-to-end tests for Step 3: confidence verification, abstention, and Jira approvals."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.models.schemas import (
    ChunkCitation,
    MeetingAnalysis,
    MeetingRecord,
    MeetingTask,
    RagAnswer,
    SpeakerJiraMap,
    TranscriptChunk,
)
from backend.services.accountability import ApprovalStore, audit_jira_tasks, verify_rag_answer
from backend.services.assignee_map import AssigneeMapStore


class TestEvidenceVerification:
    def test_high_confidence_grounded_answer(self):
        chunks = [
            TranscriptChunk(
                chunk_id="c0",
                speaker="سارا",
                text="تست احراز هویت تا فردا ساعت پنج تمام می‌شود.",
                turn_indices=[0],
            )
        ]
        cites = [
            ChunkCitation(
                chunk_id="c0",
                speaker="سارا",
                excerpt="تست احراز هویت تا فردا",
            )
        ]
        ev = verify_rag_answer(
            "سارا گفت تست احراز هویت تا فردا تمام می‌شود.",
            cites,
            chunks,
        )
        assert ev.confidence >= 0.60
        assert ev.should_abstain is False
        assert ev.unsupported_claim_rate == 0.0

    def test_ungrounded_answer_triggers_abstention(self):
        chunks = [
            TranscriptChunk(
                chunk_id="c0",
                speaker="علی",
                text="پروژه روی دیتابیس SQLite اجرا می‌شود.",
                turn_indices=[0],
            )
        ]
        ev = verify_rag_answer(
            "بودجه سال آینده معادل پانصد میلیون دلار برای خرید سرور تصویب شد.",
            [],
            chunks,
        )
        assert ev.should_abstain is True
        assert ev.confidence < 0.40
        assert ev.unsupported_claim_rate == 1.0


class TestJiraApprovalE2E:
    @pytest.fixture
    def approval_client(
        self, meeting_store, vector_store, tmp_data_dirs, monkeypatch: pytest.MonkeyPatch
    ):
        a_store = ApprovalStore(tmp_data_dirs["db"])
        map_store = AssigneeMapStore(tmp_data_dirs["db"])
        monkeypatch.setattr("backend.main.meeting_store", meeting_store)
        monkeypatch.setattr("backend.main.vector_store", vector_store)
        monkeypatch.setattr("backend.main.approval_store", a_store)
        monkeypatch.setattr("backend.main.assignee_map", map_store)
        return TestClient(app), a_store, map_store

    def test_verify_queue_approve_and_reject_flow(
        self, approval_client, meeting_store
    ):
        client, _a_store, map_store = approval_client
        map_store.upsert(
            SpeakerJiraMap(
                speaker_name="سارا",
                jira_account_id="acc-sara-1",
                jira_display_name="Sara",
            )
        )

        record = MeetingRecord(
            id="m-acc-1",
            title="بررسی امنیت",
            transcript="[۰۹:۰۰] سارا: باگ لاگین باید بررسی شود.",
            analysis=MeetingAnalysis(
                title="بررسی امنیت",
                title_en="Security Review",
                summary="بررسی لاگین",
                tasks=[
                    MeetingTask(
                        title="رفع باگ لاگین",
                        title_en="Fix login issue",
                        assignee="سارا",
                        priority="high",
                        context="سارا باگ لاگین را بررسی می‌کند",
                        context_en="Investigate login issue",
                    ),
                    MeetingTask(
                        title="تماس با ۰۹۱۲۳۴۵۶۷۸۹ برای پیگیری",
                        title_en="Call 09123456789 for follow-up",
                        assignee="نامشخص",
                        priority="medium",
                        context="شماره ۰۹۱۲۳۴۵۶۷۸۹ در تسک",
                        context_en="Phone number leaked inside Jira task",
                    ),
                ],
            ),
            created_at="2026-06-01T00:00:00+00:00",
        )
        meeting_store.save(record)

        verify_res = client.post(f"/api/meetings/{record.id}/jira/verify")
        assert verify_res.status_code == 200
        v_data = verify_res.json()
        assert len(v_data["audits"]) == 2
        assert v_data["audits"][1]["contains_pii"] is True
        assert v_data["audits"][1]["requires_human_approval"] is True

        # Using require_approval=True queues uncertain/PII tasks instead of dispatching immediately
        with patch("backend.main.create_issues", new=AsyncMock(return_value=[])) as mock_create:
            create_res = client.post(
                f"/api/meetings/{record.id}/jira/create",
                json={"require_approval": True},
            )
            assert create_res.status_code == 200
            queued = create_res.json().get("queued_for_approval", [])
            assert len(queued) >= 1
            if not any(not a["requires_human_approval"] for a in v_data["audits"]):
                mock_create.assert_not_called()

        pending = client.get("/api/approvals", params={"meeting_id": record.id, "status": "pending"}).json()
        assert len(pending) >= 1
        first_id = pending[0]["id"]

        # Approve first item and dispatch to mocked Jira
        with patch(
            "backend.main.create_issues",
            new=AsyncMock(return_value=[{"key": "KAN-501", "summary": pending[0]["summary"], "task_index": pending[0]["task_index"]}]),
        ):
            dec_res = client.post(
                f"/api/approvals/{first_id}/decide",
                json={
                    "decision": "approved",
                    "reviewer": "arvin",
                    "note": "Checked evidence and sanitized fields",
                    "dispatch_to_jira": True,
                },
            )
        assert dec_res.status_code == 200
        decided = dec_res.json()
        assert decided["status"] == "approved"
        assert decided["jira_key"] == "KAN-501"
        assert decided["reviewer"] == "arvin"

        # Double-decision is rejected safely
        dup = client.post(
            f"/api/approvals/{first_id}/decide",
            json={"decision": "rejected", "reviewer": "arvin"},
        )
        assert dup.status_code == 400

    @pytest.mark.asyncio
    async def test_rag_endpoint_attaches_confidence_and_abstention(
        self, approval_client, meeting_store, vector_store
    ):
        client, _, _ = approval_client
        record = MeetingRecord(
            id="m-rag-acc",
            title="جلسه تست",
            transcript="[۰۹:۰۰] علی: سرویس احراز هویت آماده است.",
            analysis=MeetingAnalysis(title="جلسه تست", summary="خلاصه", tasks=[]),
            created_at="2026-06-01T00:00:00+00:00",
        )
        meeting_store.save(record)
        await vector_store.index_meeting(
            record.id,
            [
                TranscriptChunk(
                    chunk_id="c0",
                    speaker="علی",
                    text="سرویس احراز هویت آماده است.",
                    turn_indices=[0],
                )
            ],
        )

        ungrounded_answer = RagAnswer(
            answer="قرارداد مالی با شرکت آلفا به ارزش دو میلیارد امضا شد.",
            sources=[],
            used_meeting_context=True,
        )
        mock_result = MagicMock()
        mock_result.output = ungrounded_answer

        with patch("backend.agents.rag.rag_agent.run", new=AsyncMock(return_value=mock_result)):
            res = client.post(
                f"/api/meetings/{record.id}/ask",
                json={"question": "قرارداد مالی چه شد؟", "privacy_mode": "hybrid"},
            )
        assert res.status_code == 200
        data = res.json()
        assert data["abstained"] is True
        assert data["confidence"] < 0.40
        assert "هشدار اطمینان پایین" in data["answer"]

    def test_english_separation_endpoints_and_reasons(
        self, approval_client, meeting_store
    ):
        client, _, _ = approval_client
        fa_rec = MeetingRecord(
            id="m-sep-fa",
            title="جلسه فارسی",
            transcript="[۰۹:۰۰] سارا: تسک آماده است.",
            analysis=MeetingAnalysis(
                title="جلسه فارسی",
                summary="خلاصه فارسی",
                tasks=[MeetingTask(title="تسک فارسی", title_en="Persian task", priority="low")],
            ),
            created_at="2026-06-01T00:00:00+00:00",
            language="fa",
        )
        en_rec = MeetingRecord(
            id="m-sep-en",
            title="English Standup",
            transcript="[09:00] Alice Bennett: Review KAN-402.",
            analysis=MeetingAnalysis(
                title="English Standup",
                title_en="English Standup",
                summary="Review auth monitoring alerts.",
                tasks=[
                    MeetingTask(
                        title="Add monitoring alerts",
                        title_en="Add monitoring alerts",
                        assignee="David Chen",
                        priority="high",
                        context="Email david.chen@example.org",
                    )
                ],
            ),
            created_at="2026-06-02T00:00:00+00:00",
            language="en",
        )
        meeting_store.save(fa_rec)
        meeting_store.save(en_rec)

        en_list = client.get("/api/meetings", params={"lang": "en"}).json()
        assert [m["id"] for m in en_list] == ["m-sep-en"]
        fa_list = client.get("/api/meetings", params={"lang": "fa"}).json()
        assert [m["id"] for m in fa_list] == ["m-sep-fa"]

        en_tasks = client.get("/api/tasks", params={"lang": "en"}).json()
        assert len(en_tasks) == 1
        assert en_tasks[0]["language"] == "en"

        verify_en = client.post(
            f"/api/meetings/{en_rec.id}/jira/verify", params={"lang": "en"}
        ).json()
        reasons_joined = " ".join(verify_en["audits"][0]["reasons"])
        assert "Evidence confidence" in reasons_joined or "Jira account" in reasons_joined or "PII" in reasons_joined
        # Ensure zero Persian characters leak into English verify reasons
        assert not any("\u0600" <= ch <= "\u06FF" for ch in reasons_joined)

        synth_en = client.get("/api/meetings/synthetic", params={"lang": "en"}).json()
        assert any(item["id"].startswith("meeting-en-") for item in synth_en)
        synth_fa = client.get("/api/meetings/synthetic", params={"lang": "fa"}).json()
        assert all(not item["id"].startswith("meeting-en-") for item in synth_fa)

