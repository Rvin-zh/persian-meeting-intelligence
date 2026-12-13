"""Shared Pydantic schemas."""

from typing import Literal

from pydantic import BaseModel, Field

PrivacyMode = Literal["baseline", "rule_based", "llm_based", "hybrid"]
AppLang = Literal["fa", "en"]


class PiiEntity(BaseModel):
    entity_type: str
    text: str
    start: int
    end: int
    placeholder: str = ""
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)
    detector: str = "rule"


class PrivacyReport(BaseModel):
    mode: PrivacyMode = "hybrid"
    entities_detected: int = 0
    entities_masked: int = 0
    false_positives_filtered: int = 0
    leakage_count: int = 0
    entity_counts: dict[str, int] = Field(default_factory=dict)
    entities: list[PiiEntity] = Field(default_factory=list)
    latency_ms: float = 0.0


class PrivacyScanRequest(BaseModel):
    text: str
    mode: PrivacyMode = "hybrid"
    use_llm: bool = False


class PrivacyScanResponse(BaseModel):
    mode: PrivacyMode
    protected_text: str
    report: PrivacyReport


class EvidenceVerification(BaseModel):
    confidence: float = Field(ge=0.0, le=1.0)
    supported_claims: int = 0
    total_claims: int = 0
    unsupported_claim_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    should_abstain: bool = False
    reason: str = ""
    cited_chunk_ids: list[str] = Field(default_factory=list)


class JiraTaskAudit(BaseModel):
    task_index: int
    title: str
    title_en: str = ""
    confidence: float = Field(ge=0.0, le=1.0)
    evidence_excerpt: str = ""
    assignee: str | None = None
    assignee_mapped: bool = False
    contains_pii: bool = False
    pii_types: list[str] = Field(default_factory=list)
    requires_human_approval: bool = True
    reasons: list[str] = Field(default_factory=list)


class ApprovalRequestRecord(BaseModel):
    id: str
    meeting_id: str
    task_index: int
    summary: str
    description: str
    priority: str = "Medium"
    assignee_account_id: str | None = None
    status: Literal["pending", "approved", "rejected"] = "pending"
    confidence: float = 0.0
    contains_pii: bool = False
    reasons: list[str] = Field(default_factory=list)
    reviewer: str = ""
    decision_note: str = ""
    jira_key: str | None = None
    created_at: str
    decided_at: str | None = None


class ApprovalDecisionRequest(BaseModel):
    decision: Literal["approved", "rejected"]
    reviewer: str = "human-reviewer"
    note: str = ""
    dispatch_to_jira: bool = False


class MeetingTask(BaseModel):
    title: str
    title_en: str = ""
    assignee: str | None = None
    deadline: str | None = None
    priority: Literal["high", "medium", "low"] = "medium"
    context: str = ""
    context_en: str = ""
    jira_key: str | None = None


class MeetingAnalysis(BaseModel):
    title: str
    title_en: str = ""
    summary: str
    key_points: list[str] = Field(default_factory=list)
    decisions: list[str] = Field(default_factory=list)
    tasks: list[MeetingTask] = Field(default_factory=list)


class ChunkCitation(BaseModel):
    chunk_id: str
    speaker: str
    excerpt: str = ""
    text: str = ""  # alias for excerpt (backward compat)


class RagAnswer(BaseModel):
    answer: str
    sources: list[ChunkCitation] = Field(default_factory=list)
    used_meeting_context: bool = False
    confidence: float | None = None
    abstained: bool = False
    verification: EvidenceVerification | None = None
    privacy_report: PrivacyReport | None = None


class TranscriptTurn(BaseModel):
    timestamp: str
    speaker: str
    text: str


class TranscriptChunk(BaseModel):
    chunk_id: str
    speaker: str
    text: str
    turn_indices: list[int]


MeetingType = Literal["general", "standup", "planning", "review"]


class MeetingRecord(BaseModel):
    id: str
    title: str
    transcript: str
    analysis: MeetingAnalysis
    created_at: str
    source: str = "upload"
    meeting_type: MeetingType = "general"
    tags: list[str] = Field(default_factory=list)
    project_key: str = ""
    language: AppLang = "fa"
    privacy_report: PrivacyReport | None = None


class CreateMeetingRequest(BaseModel):
    transcript: str
    title: str | None = None
    meeting_type: MeetingType = "general"
    tags: list[str] = Field(default_factory=list)
    project_key: str = ""
    language: AppLang = "fa"
    privacy_mode: PrivacyMode = "baseline"


class UpdateMeetingRequest(BaseModel):
    title: str | None = None
    tags: list[str] | None = None
    project_key: str | None = None
    meeting_type: MeetingType | None = None


class SpeakerJiraMap(BaseModel):
    speaker_name: str
    jira_account_id: str
    jira_display_name: str = ""


class ActionItem(BaseModel):
    meeting_id: str
    meeting_title: str
    meeting_type: MeetingType = "general"
    project_key: str = ""
    language: AppLang = "fa"
    task_index: int
    title: str
    title_en: str = ""
    assignee: str | None = None
    deadline: str | None = None
    priority: Literal["high", "medium", "low"] = "medium"
    jira_key: str | None = None


class SpeakerStat(BaseModel):
    speaker: str
    turns: int
    percent: float


class AskRequest(BaseModel):
    question: str
    privacy_mode: PrivacyMode = "hybrid"
    language: AppLang = "fa"


class TranscribeResponse(BaseModel):
    transcript: str


class FacilitationReport(BaseModel):
    what_went_well: list[str] = Field(default_factory=list)
    improvements: list[str] = Field(default_factory=list)
    next_meeting_agenda: list[str] = Field(default_factory=list)
    timebox_suggestion: str = ""
    coaching_summary: str = ""
    facilitator_score: int | None = Field(default=None, ge=1, le=5)


class JiraPreviewIssue(BaseModel):
    summary: str
    description: str
    priority: str
    task_index: int


class JiraCreateRequest(BaseModel):
    task_indices: list[int] | None = None
    require_approval: bool = False
    reviewer: str = ""

