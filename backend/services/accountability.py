"""Evidence verification, confidence scoring, and human-in-the-loop Jira approvals."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable
from uuid import uuid4

from backend.models.schemas import (
    AppLang,
    ApprovalRequestRecord,
    EvidenceVerification,
    JiraPreviewIssue,
    JiraTaskAudit,
    MeetingTask,
)
from backend.services.database import connect, init_db
from backend.services.privacy import detect_pii_entities, normalize_digits

_PLACEHOLDER_RE = re.compile(r"<[A-Z_]+_\d+>|\[MASKED:[A-Z_]+\]")
_TOKEN_RE = re.compile(r"[\w]+", re.UNICODE)
_SENTENCE_SPLIT_RE = re.compile(r"[.\n!؟?]+")

_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "is",
        "in",
        "to",
        "of",
        "for",
        "with",
        "on",
        "that",
        "this",
        "said",
        "در",
        "به",
        "از",
        "که",
        "این",
        "است",
        "را",
        "با",
        "برای",
        "گفت",
        "شد",
        "شود",
        "طبق",
    }
)


def _normalize_bilingual(text: str) -> str:
    cleaned = _PLACEHOLDER_RE.sub(" ", text or "")
    cleaned = normalize_digits(cleaned)
    cleaned = cleaned.replace("\u200c", " ").replace("ي", "ی").replace("ك", "ک")
    return cleaned.lower()


def _content_tokens(text: str) -> set[str]:
    norm = _normalize_bilingual(text)
    tokens = {
        tok
        for tok in _TOKEN_RE.findall(norm)
        if len(tok) >= 2 and tok not in _STOPWORDS
    }
    return tokens


def _char_trigrams(text: str) -> set[str]:
    norm = re.sub(r"\s+", " ", _normalize_bilingual(text)).strip()
    if len(norm) < 3:
        return set()
    return {norm[i : i + 3] for i in range(len(norm) - 2)}


def _overlap_score(claim: str, evidence: str) -> float:
    c_tokens = _content_tokens(claim)
    e_tokens = _content_tokens(evidence)
    if not c_tokens or not e_tokens:
        return 0.0
    token_cov = len(c_tokens & e_tokens) / max(len(c_tokens), 1)
    c_tri = _char_trigrams(claim)
    e_tri = _char_trigrams(evidence)
    tri_cov = len(c_tri & e_tri) / max(len(c_tri), 1) if c_tri else 0.0
    return round(min(1.0, 0.7 * token_cov + 0.3 * tri_cov), 4)


def verify_rag_answer(
    answer_text: str,
    cited_chunks: list,
    retrieved_chunks: list,
    *,
    min_confidence: float = 0.40,
    lang: AppLang = "fa",
) -> EvidenceVerification:
    """Measure grounding support of a generated RAG answer against retrieved evidence."""
    cited_ids = [getattr(c, "chunk_id", "") for c in cited_chunks if getattr(c, "chunk_id", "")]
    evidence_texts: list[str] = []
    for c in retrieved_chunks:
        t = getattr(c, "text", "") or ""
        if t:
            evidence_texts.append(t)
    for c in cited_chunks:
        t = getattr(c, "excerpt", "") or getattr(c, "text", "") or ""
        if t:
            evidence_texts.append(t)

    combined_evidence = "\n".join(evidence_texts).strip()
    claims = [
        seg.strip()
        for seg in _SENTENCE_SPLIT_RE.split(answer_text or "")
        if len(seg.strip()) >= 6
    ]

    if not claims or not combined_evidence:
        empty_reason = (
            "Insufficient evidence in retrieved transcript chunks to support this answer."
            if lang == "en"
            else "شواهد کافی در بخش‌های بازیابی‌شده برای پشتیبانی از پاسخ یافت نشد."
        )
        return EvidenceVerification(
            confidence=0.0,
            supported_claims=0,
            total_claims=len(claims),
            unsupported_claim_rate=1.0 if claims else 0.0,
            should_abstain=True,
            reason=empty_reason,
            cited_chunk_ids=cited_ids,
        )

    scores: list[float] = []
    supported = 0
    for claim in claims:
        best = max((_overlap_score(claim, ev) for ev in evidence_texts), default=0.0)
        # Boost slightly if claim aligns across combined evidence
        comb = _overlap_score(claim, combined_evidence)
        score = max(best, comb)
        scores.append(score)
        if score >= 0.30:
            supported += 1

    mean_score = sum(scores) / len(scores)
    citation_bonus = 0.12 if cited_ids else 0.0
    confidence = round(min(1.0, mean_score + citation_bonus), 4)
    unsupported_rate = round((len(claims) - supported) / len(claims), 4)
    should_abstain = confidence < min_confidence or supported == 0

    if lang == "en":
        reason = (
            "Evidence aligns sufficiently with retrieved transcript chunks."
            if not should_abstain
            else f"Low evidence confidence ({confidence:.2f} < {min_confidence:.2f}); human verification required."
        )
    else:
        reason = (
            "تطابق شواهد با بخش‌های بازیابی‌شده کافی است."
            if not should_abstain
            else f"اطمینان شواهد پایین است ({confidence:.2f} < {min_confidence:.2f})؛ نیاز به بررسی انسانی یا شفاف‌سازی."
        )
    return EvidenceVerification(
        confidence=confidence,
        supported_claims=supported,
        total_claims=len(claims),
        unsupported_claim_rate=unsupported_rate,
        should_abstain=should_abstain,
        reason=reason,
        cited_chunk_ids=cited_ids,
    )


def audit_jira_tasks(
    tasks: list[MeetingTask],
    transcript: str,
    assignee_resolver: Callable[[str | None], str | None],
    *,
    confidence_threshold: float = 0.60,
    lang: AppLang = "fa",
) -> list[JiraTaskAudit]:
    """Audit extracted action items for evidence confidence, assignee mapping, and PII exposure."""
    lines = [ln.strip() for ln in (transcript or "").splitlines() if ln.strip()]
    audits: list[JiraTaskAudit] = []

    for idx, task in enumerate(tasks):
        claim = " ".join(
            part for part in (task.title, task.title_en, task.context, task.context_en) if part
        )
        best_score = 0.0
        best_excerpt = ""
        for ln in lines:
            sc = _overlap_score(claim, ln)
            if sc > best_score:
                best_score = sc
                best_excerpt = ln[:140]
        if not lines and transcript:
            best_score = _overlap_score(claim, transcript)
            best_excerpt = transcript[:140]

        mapped_account = assignee_resolver(task.assignee) if task.assignee else None
        assignee_mapped = bool(mapped_account)

        # Scan outbound Jira text fields for PII leakage risk
        outbound_text = "\n".join(
            part
            for part in (task.title, task.title_en, task.context, task.context_en, task.assignee or "")
            if part
        )
        entities, _ = detect_pii_entities(outbound_text, mode="hybrid")
        pii_types = sorted({e.entity_type for e in entities})
        contains_pii = len(pii_types) > 0

        reasons: list[str] = []
        if best_score < confidence_threshold:
            reasons.append(
                f"Evidence confidence below threshold ({best_score:.2f} < {confidence_threshold:.2f})"
                if lang == "en"
                else f"اطمینان شواهد کمتر از آستانه ({best_score:.2f} < {confidence_threshold:.2f})"
            )
        if not assignee_mapped:
            if lang == "en":
                reasons.append(
                    "Task assignee is not mapped to a Jira account"
                    if task.assignee
                    else "Task assignee is unspecified"
                )
            else:
                reasons.append(
                    "مسئول تسک به حساب Jira نگاشت نشده است"
                    if task.assignee
                    else "مسئول تسک نامشخص است"
                )
        if contains_pii:
            reasons.append(
                f"Potential sensitive PII detected in task fields ({', '.join(pii_types)})"
                if lang == "en"
                else f"احتمال وجود داده حساس در متن تسک ({', '.join(pii_types)})"
            )

        audits.append(
            JiraTaskAudit(
                task_index=idx,
                title=task.title,
                title_en=task.title_en,
                confidence=round(best_score, 4),
                evidence_excerpt=best_excerpt,
                assignee=task.assignee,
                assignee_mapped=assignee_mapped,
                contains_pii=contains_pii,
                pii_types=pii_types,
                requires_human_approval=len(reasons) > 0,
                reasons=reasons,
            )
        )

    return audits


class ApprovalStore:
    """SQLite-backed human-in-the-loop approval queue for Jira issue creation."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        init_db(self.db_path)

    def create_request(
        self,
        meeting_id: str,
        issue: JiraPreviewIssue,
        *,
        assignee_account_id: str | None = None,
        audit: JiraTaskAudit | None = None,
    ) -> ApprovalRequestRecord:
        now = datetime.now(timezone.utc).isoformat()
        approval_id = uuid4().hex[:12]
        confidence = audit.confidence if audit else 0.0
        contains_pii = audit.contains_pii if audit else False
        reasons = audit.reasons if audit else ["تأیید دستی کاربر"]

        with connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO jira_approval_queue (
                    id, meeting_id, task_index, summary, description, priority,
                    assignee_account_id, status, confidence, contains_pii,
                    reasons_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?, ?, ?)
                """,
                (
                    approval_id,
                    meeting_id,
                    issue.task_index,
                    issue.summary,
                    issue.description,
                    issue.priority,
                    assignee_account_id,
                    float(confidence),
                    1 if contains_pii else 0,
                    json.dumps(reasons, ensure_ascii=False),
                    now,
                ),
            )
            conn.commit()
        return self.get_request(approval_id)  # type: ignore[return-value]

    def get_request(self, approval_id: str) -> ApprovalRequestRecord | None:
        with connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM jira_approval_queue WHERE id = ?", (approval_id,)
            ).fetchone()
        return self._row_to_record(row) if row else None

    def list_requests(
        self,
        *,
        status: str | None = None,
        meeting_id: str | None = None,
    ) -> list[ApprovalRequestRecord]:
        sql = "SELECT * FROM jira_approval_queue WHERE 1=1"
        params: list[object] = []
        if status:
            sql += " AND status = ?"
            params.append(status)
        if meeting_id:
            sql += " AND meeting_id = ?"
            params.append(meeting_id)
        sql += " ORDER BY created_at DESC"
        with connect(self.db_path) as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_record(r) for r in rows]

    def decide(
        self,
        approval_id: str,
        decision: str,
        *,
        reviewer: str = "human-reviewer",
        note: str = "",
        jira_key: str | None = None,
    ) -> ApprovalRequestRecord | None:
        now = datetime.now(timezone.utc).isoformat()
        with connect(self.db_path) as conn:
            cur = conn.execute(
                """
                UPDATE jira_approval_queue
                SET status = ?, reviewer = ?, decision_note = ?, jira_key = COALESCE(?, jira_key), decided_at = ?
                WHERE id = ?
                """,
                (decision, reviewer, note, jira_key, now, approval_id),
            )
            conn.commit()
            if cur.rowcount == 0:
                return None
        return self.get_request(approval_id)

    @staticmethod
    def _row_to_record(row: object) -> ApprovalRequestRecord:
        return ApprovalRequestRecord(
            id=row["id"],
            meeting_id=row["meeting_id"],
            task_index=row["task_index"],
            summary=row["summary"],
            description=row["description"],
            priority=row["priority"],
            assignee_account_id=row["assignee_account_id"],
            status=row["status"],
            confidence=row["confidence"],
            contains_pii=bool(row["contains_pii"]),
            reasons=json.loads(row["reasons_json"] or "[]"),
            reviewer=row["reviewer"] or "",
            decision_note=row["decision_note"] or "",
            jira_key=row["jira_key"],
            created_at=row["created_at"],
            decided_at=row["decided_at"],
        )
