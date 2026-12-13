from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse

from backend.agents.rag import ask_meeting
from backend.config import (
    GOOGLE_API_KEY,
    JIRA_API_TOKEN,
    JIRA_EMAIL,
    JIRA_SITE_URL,
    CHROMA_DIR,
    SQLITE_PATH,
)
from backend.models.schemas import (
    ActionItem,
    AppLang,
    ApprovalDecisionRequest,
    ApprovalRequestRecord,
    AskRequest,
    CreateMeetingRequest,
    FacilitationReport,
    JiraCreateRequest,
    JiraTaskAudit,
    MeetingRecord,
    MeetingType,
    PrivacyScanRequest,
    PrivacyScanResponse,
    SpeakerJiraMap,
    SpeakerStat,
    TranscribeResponse,
    UpdateMeetingRequest,
)
from backend.services.accountability import ApprovalStore, audit_jira_tasks
from backend.services.assignee_map import AssigneeMapStore
from backend.services.audio_transcribe import transcribe_audio
from backend.services.export import meeting_to_markdown
from backend.services.facilitation import build_facilitation_report
from backend.services.ingest import ingest_meeting
from backend.services.jira import create_issues, preview_issues
from backend.services.meeting_store import MeetingStore
from backend.services.privacy import protect_text
from backend.services.stats import speaker_participation
from backend.services.gemini_errors import http_exception_from_gemini_error
from backend.services.vector_store import VectorStore

app = FastAPI(title="دستیار جلسه", version="0.2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:4321", "http://127.0.0.1:4321"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

meeting_store = MeetingStore(SQLITE_PATH)
vector_store = VectorStore(CHROMA_DIR)
assignee_map = AssigneeMapStore(SQLITE_PATH)
approval_store = ApprovalStore(SQLITE_PATH)


@app.get("/api/health")
async def health() -> dict:
    return {
        "status": "ok",
        "google_api": bool(GOOGLE_API_KEY),
        "jira_configured": bool(JIRA_EMAIL and JIRA_API_TOKEN),
        "jira_site": JIRA_SITE_URL,
        "database": str(SQLITE_PATH),
    }


@app.get("/api/meetings")
async def list_meetings(
    q: str | None = Query(None, description="جستجو در عنوان و خلاصه"),
    type: MeetingType | None = Query(None, alias="type"),
    project: str | None = Query(None),
    tag: str | None = Query(None),
    lang: AppLang | None = Query(None),
) -> list[MeetingRecord]:
    if q and q.strip():
        return meeting_store.search(
            q.strip(), meeting_type=type, project_key=project, tag=tag, language=lang
        )
    return meeting_store.list_all(
        meeting_type=type, project_key=project, tag=tag, language=lang
    )


@app.get("/api/tasks", response_model=list[ActionItem])
async def list_tasks(
    open_only: bool = Query(False, description="فقط تسک‌های بدون Jira key"),
    lang: AppLang | None = Query(None),
) -> list[ActionItem]:
    return meeting_store.list_action_items(open_only=open_only, language=lang)


@app.get("/api/meetings/synthetic")
async def list_synthetic(lang: AppLang | None = Query(None)) -> list[dict[str, str]]:
    return meeting_store.list_synthetic(language=lang)


@app.post("/api/transcribe", response_model=TranscribeResponse)
async def transcribe_meeting_audio(
    file: UploadFile = File(..., description="فایل صوتی جلسه"),
    lang: AppLang = Query("fa"),
) -> TranscribeResponse:
    if not GOOGLE_API_KEY:
        raise HTTPException(
            status_code=400,
            detail="GOOGLE_API_KEY is not configured"
            if lang == "en"
            else "GOOGLE_API_KEY تنظیم نشده است",
        )
    try:
        data = await file.read()
        transcript = await transcribe_audio(
            data,
            filename=file.filename,
            content_type=file.content_type,
            lang=lang,
        )
        return TranscribeResponse(transcript=transcript)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise http_exception_from_gemini_error(exc, context="رونویسی صوت") from exc


@app.post("/api/meetings/synthetic/{file_id}", response_model=MeetingRecord)
async def create_from_synthetic(file_id: str) -> MeetingRecord:
    try:
        transcript = meeting_store.load_synthetic(file_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    synth_lang: AppLang = "en" if file_id.startswith("meeting-en-") else "fa"
    try:
        return await ingest_meeting(
            transcript,
            source=f"synthetic:{file_id}",
            language=synth_lang,
            store=meeting_store,
            vector_store=vector_store,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise http_exception_from_gemini_error(exc, context="پردازش") from exc


@app.post("/api/privacy/scan", response_model=PrivacyScanResponse)
async def scan_privacy(body: PrivacyScanRequest) -> PrivacyScanResponse:
    protected, report = protect_text(body.text, mode=body.mode)
    return PrivacyScanResponse(
        mode=body.mode,
        protected_text=protected,
        report=report,
    )


@app.post("/api/meetings", response_model=MeetingRecord)
async def create_meeting(body: CreateMeetingRequest) -> MeetingRecord:
    if not body.transcript.strip():
        raise HTTPException(status_code=400, detail="transcript الزامی است")
    try:
        return await ingest_meeting(
            body.transcript,
            title=body.title,
            meeting_type=body.meeting_type,
            tags=body.tags,
            project_key=body.project_key,
            language=body.language,
            privacy_mode=body.privacy_mode,
            store=meeting_store,
            vector_store=vector_store,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise http_exception_from_gemini_error(exc, context="پردازش") from exc


@app.get("/api/meetings/{meeting_id}/export")
async def export_meeting(meeting_id: str) -> PlainTextResponse:
    record = meeting_store.get(meeting_id)
    if not record:
        raise HTTPException(status_code=404, detail="جلسه یافت نشد")
    md = meeting_to_markdown(record)
    filename = f"meeting-{meeting_id}.md"
    return PlainTextResponse(
        content=md,
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.get("/api/meetings/{meeting_id}/speakers", response_model=list[SpeakerStat])
async def meeting_speakers(meeting_id: str) -> list[SpeakerStat]:
    record = meeting_store.get(meeting_id)
    if not record:
        raise HTTPException(status_code=404, detail="جلسه یافت نشد")
    stats = speaker_participation(record.transcript)
    return [SpeakerStat(**s) for s in stats]


@app.get("/api/meetings/{meeting_id}/facilitation", response_model=FacilitationReport)
async def meeting_facilitation(meeting_id: str) -> FacilitationReport:
    record = meeting_store.get(meeting_id)
    if not record:
        raise HTTPException(status_code=404, detail="جلسه یافت نشد")
    try:
        return await build_facilitation_report(record)
    except Exception as exc:
        raise http_exception_from_gemini_error(exc, context="راهنمای جلسه") from exc


@app.get("/api/meetings/{meeting_id}", response_model=MeetingRecord)
async def get_meeting(meeting_id: str) -> MeetingRecord:
    record = meeting_store.get(meeting_id)
    if not record:
        raise HTTPException(status_code=404, detail="جلسه یافت نشد")
    return record


@app.patch("/api/meetings/{meeting_id}", response_model=MeetingRecord)
async def update_meeting(meeting_id: str, body: UpdateMeetingRequest) -> MeetingRecord:
    record = meeting_store.update(meeting_id, body)
    if not record:
        raise HTTPException(status_code=404, detail="جلسه یافت نشد")
    return record


@app.delete("/api/meetings/{meeting_id}")
async def delete_meeting(meeting_id: str) -> dict:
    if not meeting_store.get(meeting_id):
        raise HTTPException(status_code=404, detail="جلسه یافت نشد")
    meeting_store.delete(meeting_id)
    vector_store.delete_meeting(meeting_id)
    return {"deleted": meeting_id}


@app.post("/api/meetings/{meeting_id}/ask")
async def ask_question(meeting_id: str, body: AskRequest):
    record = meeting_store.get(meeting_id)
    if not record:
        raise HTTPException(status_code=404, detail="جلسه یافت نشد")
    if not body.question.strip():
        raise HTTPException(status_code=400, detail="سوال الزامی است")
    try:
        answer = await ask_meeting(
            meeting_id,
            body.question,
            vector_store,
            privacy_mode=body.privacy_mode,
            lang=body.language,
        )
        return answer
    except Exception as exc:
        raise http_exception_from_gemini_error(exc, context="RAG") from exc


@app.post("/api/meetings/{meeting_id}/jira/preview")
async def jira_preview(meeting_id: str):
    record = meeting_store.get(meeting_id)
    if not record:
        raise HTTPException(status_code=404, detail="جلسه یافت نشد")
    issues = preview_issues(
        record.analysis.tasks,
        record.title,
        record.analysis.title_en,
    )
    return {"issues": issues}


@app.post("/api/meetings/{meeting_id}/jira/verify")
async def jira_verify(meeting_id: str, lang: AppLang = Query("fa")) -> dict:
    record = meeting_store.get(meeting_id)
    if not record:
        raise HTTPException(status_code=404, detail="جلسه یافت نشد")
    audits = audit_jira_tasks(
        record.analysis.tasks,
        record.transcript,
        assignee_map.resolve_account_id,
        lang=lang,
    )
    return {
        "meeting_id": meeting_id,
        "audits": audits,
        "requires_any_approval": any(a.requires_human_approval for a in audits),
    }


@app.post("/api/meetings/{meeting_id}/jira/approvals")
async def request_jira_approvals(
    meeting_id: str,
    body: JiraCreateRequest | None = None,
    lang: AppLang = Query("fa"),
) -> dict:
    record = meeting_store.get(meeting_id)
    if not record:
        raise HTTPException(status_code=404, detail="جلسه یافت نشد")

    issues = preview_issues(
        record.analysis.tasks,
        record.title,
        record.analysis.title_en,
    )
    if body and body.task_indices is not None:
        selected = [issues[i] for i in body.task_indices if 0 <= i < len(issues)]
    else:
        selected = issues

    if not selected:
        raise HTTPException(status_code=400, detail="تسکی برای ثبت درخواست تأیید نیست")

    audits = {
        a.task_index: a
        for a in audit_jira_tasks(
            record.analysis.tasks,
            record.transcript,
            assignee_map.resolve_account_id,
            lang=lang,
        )
    }
    queued: list[ApprovalRequestRecord] = []
    for issue in selected:
        task = record.analysis.tasks[issue.task_index]
        acct = assignee_map.resolve_account_id(task.assignee)
        queued.append(
            approval_store.create_request(
                meeting_id,
                issue,
                assignee_account_id=acct,
                audit=audits.get(issue.task_index),
            )
        )
    return {"queued": queued}


@app.get("/api/approvals", response_model=list[ApprovalRequestRecord])
async def list_approvals(
    status: str | None = Query(None),
    meeting_id: str | None = Query(None),
) -> list[ApprovalRequestRecord]:
    return approval_store.list_requests(status=status, meeting_id=meeting_id)


@app.post("/api/approvals/{approval_id}/decide", response_model=ApprovalRequestRecord)
async def decide_approval(
    approval_id: str, body: ApprovalDecisionRequest
) -> ApprovalRequestRecord:
    req = approval_store.get_request(approval_id)
    if not req:
        raise HTTPException(status_code=404, detail="درخواست تأیید یافت نشد")
    if req.status != "pending":
        raise HTTPException(status_code=400, detail="این درخواست قبلاً بررسی شده است")

    jira_key: str | None = None
    if body.decision == "approved" and body.dispatch_to_jira:
        from backend.models.schemas import JiraPreviewIssue

        issue = JiraPreviewIssue(
            summary=req.summary,
            description=req.description,
            priority=req.priority,
            task_index=req.task_index,
        )
        try:
            created = await create_issues([issue], assignee_account_ids=[req.assignee_account_id])
            if created and created[0].get("key"):
                jira_key = created[0]["key"]
                meeting_store.update_task_jira_keys(req.meeting_id, req.task_index, jira_key)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"خطا در Jira: {exc}") from exc

    updated = approval_store.decide(
        approval_id,
        body.decision,
        reviewer=body.reviewer,
        note=body.note,
        jira_key=jira_key,
    )
    if not updated:
        raise HTTPException(status_code=404, detail="درخواست تأیید یافت نشد")
    return updated


@app.post("/api/meetings/{meeting_id}/jira/create")
async def jira_create(meeting_id: str, body: JiraCreateRequest | None = None):
    record = meeting_store.get(meeting_id)
    if not record:
        raise HTTPException(status_code=404, detail="جلسه یافت نشد")

    issues = preview_issues(
        record.analysis.tasks,
        record.title,
        record.analysis.title_en,
    )
    if body and body.task_indices is not None:
        selected = [issues[i] for i in body.task_indices if 0 <= i < len(issues)]
    else:
        selected = issues

    if not selected:
        raise HTTPException(status_code=400, detail="تسکی برای ارسال نیست")

    queued_for_approval: list[ApprovalRequestRecord] = []
    if body and body.require_approval:
        audits = {
            a.task_index: a
            for a in audit_jira_tasks(
                record.analysis.tasks,
                record.transcript,
                assignee_map.resolve_account_id,
            )
        }
        auto_send = []
        for issue in selected:
            audit = audits.get(issue.task_index)
            if audit and audit.requires_human_approval:
                task = record.analysis.tasks[issue.task_index]
                acct = assignee_map.resolve_account_id(task.assignee)
                queued_for_approval.append(
                    approval_store.create_request(
                        meeting_id,
                        issue,
                        assignee_account_id=acct,
                        audit=audit,
                    )
                )
            else:
                auto_send.append(issue)
        selected = auto_send
        if not selected:
            return {"created": [], "queued_for_approval": queued_for_approval}

    assignee_ids = [
        assignee_map.resolve_account_id(
            record.analysis.tasks[issue.task_index].assignee
        )
        for issue in selected
    ]

    try:
        created = await create_issues(selected, assignee_account_ids=assignee_ids)
        for item in created:
            idx = item.get("task_index")
            key = item.get("key")
            if idx is not None and key:
                meeting_store.update_task_jira_keys(meeting_id, idx, key)
        payload: dict[str, object] = {"created": created}
        if queued_for_approval:
            payload["queued_for_approval"] = queued_for_approval
        return payload
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"خطا در Jira: {exc}") from exc


# --- Assignee mapping (Sprint 3 lite) ---


@app.get("/api/settings/assignee-map", response_model=list[SpeakerJiraMap])
async def list_assignee_map() -> list[SpeakerJiraMap]:
    return assignee_map.list_all()


@app.put("/api/settings/assignee-map", response_model=SpeakerJiraMap)
async def upsert_assignee_map(entry: SpeakerJiraMap) -> SpeakerJiraMap:
    if not entry.speaker_name.strip() or not entry.jira_account_id.strip():
        raise HTTPException(status_code=400, detail="نام گوینده و accountId الزامی است")
    return assignee_map.upsert(entry)


@app.delete("/api/settings/assignee-map/{speaker_name}")
async def delete_assignee_map(speaker_name: str) -> dict:
    if not assignee_map.delete(speaker_name):
        raise HTTPException(status_code=404, detail="نگاشت یافت نشد")
    return {"deleted": speaker_name}
