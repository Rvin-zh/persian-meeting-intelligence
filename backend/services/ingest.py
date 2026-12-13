from backend.agents.analysis import analyze_transcript
from backend.config import CHROMA_DIR, SQLITE_PATH
from backend.models.schemas import (
    AppLang,
    MeetingAnalysis,
    MeetingRecord,
    MeetingType,
    PrivacyMode,
    PrivacyReport,
)
from backend.services.meeting_store import MeetingStore
from backend.services.privacy import PseudonymVault, protect_text
from backend.services.transcript import (
    chunk_transcript,
    format_transcript,
    parse_transcript,
)
from backend.services.vector_store import VectorStore


async def ingest_meeting(
    transcript: str,
    *,
    title: str | None = None,
    source: str = "upload",
    meeting_type: MeetingType = "general",
    tags: list[str] | None = None,
    project_key: str = "",
    language: AppLang = "fa",
    privacy_mode: PrivacyMode = "baseline",
    store: MeetingStore | None = None,
    vector_store: VectorStore | None = None,
) -> MeetingRecord:
    meeting_store = store or MeetingStore(SQLITE_PATH)
    vectors = vector_store or VectorStore(CHROMA_DIR)

    turns = parse_transcript(transcript)
    if not turns:
        raise ValueError("transcript خالی یا نامعتبر است")

    formatted = format_transcript(turns)
    privacy_report: PrivacyReport | None = None
    transcript_for_llm = formatted
    if privacy_mode != "baseline":
        vault = PseudonymVault()
        transcript_for_llm, privacy_report = protect_text(
            formatted, mode=privacy_mode, vault=vault
        )

    analysis: MeetingAnalysis = await analyze_transcript(transcript_for_llm, meeting_type)
    if title:
        analysis.title = title

    meeting_id = MeetingStore.new_id()
    turns_for_index = (
        parse_transcript(transcript_for_llm) if privacy_mode != "baseline" else turns
    )
    chunks = chunk_transcript(turns_for_index or turns)
    await vectors.index_meeting(meeting_id, chunks)

    record = MeetingRecord(
        id=meeting_id,
        title=analysis.title,
        transcript=formatted,
        analysis=analysis,
        created_at=MeetingStore.now_iso(),
        source=source,
        meeting_type=meeting_type,
        tags=tags or [],
        project_key=project_key.strip(),
        language=language,
        privacy_report=privacy_report,
    )
    meeting_store.save(record)
    return record
