import os
import re

from pydantic_ai import Agent

from backend.config import GEMINI_MODEL, GOOGLE_API_KEY
from backend.models.schemas import AppLang, ChunkCitation, PrivacyMode, PrivacyReport, RagAnswer
from backend.services.accountability import verify_rag_answer
from backend.services.privacy import PseudonymVault, detect_pii_leakage, protect_text
from backend.services.vector_store import VectorStore

if GOOGLE_API_KEY:
    os.environ.setdefault("GOOGLE_API_KEY", GOOGLE_API_KEY)

# Greetings / chit-chat — no transcript retrieval
_SMALL_TALK_RE = re.compile(
    r"^[\s!?.,]*("
    r"سلام|درود|صبح بخیر|عصر بخیر|hello|hi|hey|howdy|"
    r"thanks|thank you|thx|ممنون|متشکرم|مرسی|"
    r"خداحافظ|bye|goodbye|"
    r"چطوری|چطورید|خوبی|how are you"
    r")[\s!?.,]*$",
    re.IGNORECASE | re.UNICODE,
)

rag_agent = Agent(
    GEMINI_MODEL,
    output_type=RagAnswer,
    system_prompt=(
        "You answer questions about a meeting using ONLY the transcript context provided in the user message. "
        "Reply in Persian unless the user writes in English. "
        "Write a natural conversational answer — summarize and paraphrase; never paste long raw transcript blocks. "
        "Weave attributions naturally (e.g. «علی گفت که...»). "
        "In `sources`, include ONLY chunk_ids you actually relied on, each with a short excerpt (max 15 words) — "
        "not the full chunk text. "
        "Set used_meeting_context=true when you used transcript context, false otherwise. "
        "If the answer is not in the context, say «در این جلسه یافت نشد» and leave sources empty."
    ),
)

_chitchat_agent = Agent(
    GEMINI_MODEL,
    output_type=RagAnswer,
    system_prompt=(
        "You are a friendly meeting assistant. The user sent a greeting or small talk, NOT a meeting question. "
        "Reply briefly in Persian (or match their language). "
        "Invite them to ask about the meeting (decisions, tasks, deadlines). "
        "Set used_meeting_context=false and sources=[]."
    ),
)


def is_small_talk(question: str) -> bool:
    q = question.strip()
    if not q:
        return True
    if _SMALL_TALK_RE.match(q):
        return True
    # Very short non-question utterances
    if len(q) <= 12 and "?" not in q and "؟" not in q:
        return True
    return False


def _build_context_block(chunks) -> str:
    if not chunks:
        return ""
    lines = []
    for chunk in chunks:
        lines.append(f"[{chunk.chunk_id}] {chunk.speaker}: {chunk.text}")
    return "\n".join(lines)


async def ask_meeting(
    meeting_id: str,
    question: str,
    vector_store: VectorStore,
    *,
    privacy_mode: PrivacyMode = "hybrid",
    lang: AppLang = "fa",
) -> RagAnswer:
    question = question.strip()
    if not question:
        return RagAnswer(
            answer="Please enter your question." if lang == "en" else "لطفاً سوال خود را بنویسید.",
            sources=[],
            used_meeting_context=False,
        )

    if is_small_talk(question):
        result = await _chitchat_agent.run(f"User message: {question}")
        out = result.output
        out.used_meeting_context = False
        out.sources = []
        return out

    chunks = await vector_store.search(meeting_id, question, top_k=4)
    if not chunks:
        return RagAnswer(
            answer=(
                "No relevant information was found in this meeting."
                if lang == "en"
                else "در این جلسه اطلاعاتی مرتبط با این سوال یافت نشد."
            ),
            sources=[],
            used_meeting_context=True,
            confidence=0.0,
            abstained=True,
        )

    raw_context = _build_context_block(chunks)
    vault = PseudonymVault()
    protected_context, ctx_report = protect_text(
        raw_context, mode=privacy_mode, vault=vault
    )
    protected_question, q_report = protect_text(
        question, mode=privacy_mode, vault=vault
    )

    lang_hint = " (Reply in English.)" if lang == "en" else ""
    prompt = (
        f"--- Transcript context (internal, do not dump verbatim) ---\n{protected_context}\n"
        f"--- End context ---\n\n"
        f"User question{lang_hint}: {protected_question}"
    )
    result = await rag_agent.run(prompt)
    answer = result.output
    answer.used_meeting_context = True

    # Aggregate entity detection + measure if any raw PII leaked verbatim into output.
    leak_count, _ = detect_pii_leakage(answer.answer, vault.raw_values())
    merged_counts: dict[str, int] = dict(ctx_report.entity_counts)
    for k, v in q_report.entity_counts.items():
        merged_counts[k] = merged_counts.get(k, 0) + v
    answer.privacy_report = PrivacyReport(
        mode=privacy_mode,
        entities_detected=ctx_report.entities_detected + q_report.entities_detected,
        entities_masked=ctx_report.entities_masked + q_report.entities_masked,
        false_positives_filtered=(
            ctx_report.false_positives_filtered + q_report.false_positives_filtered
        ),
        leakage_count=leak_count,
        entity_counts=merged_counts,
        entities=[*ctx_report.entities, *q_report.entities],
        latency_ms=round(ctx_report.latency_ms + q_report.latency_ms, 3),
    )

    # Trim source excerpts for UI footnotes only
    trimmed_sources: list[ChunkCitation] = []
    for src in answer.sources:
        excerpt = (src.excerpt or src.text or "").strip()
        if len(excerpt) > 120:
            excerpt = excerpt[:117] + "…"
        trimmed_sources.append(
            ChunkCitation(
                chunk_id=src.chunk_id,
                speaker=src.speaker,
                excerpt=excerpt,
                text=excerpt,
            )
        )
    answer.sources = trimmed_sources

    verification = verify_rag_answer(answer.answer, answer.sources, chunks, lang=lang)
    answer.verification = verification
    answer.confidence = verification.confidence
    answer.abstained = verification.should_abstain
    if verification.should_abstain and "یافت نشد" not in answer.answer and "not found" not in answer.answer.lower():
        if lang == "en":
            answer.answer = (
                f"Low confidence warning ({verification.confidence:.2f}): Insufficient transcript evidence to fully verify this response.\n\n"
                f"{answer.answer}"
            )
        else:
            answer.answer = (
                f"هشدار اطمینان پایین ({verification.confidence:.2f}): شواهد کافی در متن جلسه برای تایید کامل این پاسخ یافت نشد.\n\n"
                f"{answer.answer}"
            )
    return answer
