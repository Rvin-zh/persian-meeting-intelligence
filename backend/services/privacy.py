"""Privacy-aware preprocessing and bilingual Persian-English PII protection.

Provides four selectable operating modes for controlled privacy-utility research:
  - baseline:   no detection or masking
  - rule_based: regex/checksum recognisers with fixed [MASKED:<TYPE>] redaction
  - llm_based:  contextual NER (optional live LLM extractor or offline contextual matcher)
  - hybrid:     rule recognisers + contextual false-positive filtering + reversible PseudonymVault
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Callable, Iterable

from backend.models.schemas import PiiEntity, PrivacyMode, PrivacyReport

_DIGIT_TRANS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")

# Non-PII technical false-positive patterns frequently seen in bilingual engineering meetings.
_TECH_FALSE_POSITIVE_RE = re.compile(
    r"^(?:"
    r"[A-Z]{2,10}-\d{1,6}|"
    r"v\d+\.\d+(?:\.\d+)*|"
    r"(?:HTTP|Status|Code)?\s*(?:200|201|204|400|401|403|404|429|500|502|503)|"
    r"\d+(?:\.\d+)?\s*(?:ms|s|sec|rps|qps|kb|mb|gb)|"
    r"Sprint\s+\d+|"
    r"Python\s+\d+(?:\.\d+)?|"
    r"ChromaDB|FastAPI|Pydantic\s+AI|PostgreSQL|SQLite|API\s+Gateway|"
    r"Read\s+Committed|Snapshot\s+Isolation|Refresh\s+Token|Dead\s+Letter"
    r")$",
    re.IGNORECASE | re.UNICODE,
)

# Technical bigrams/titles starting with capitals that should never be flagged as PERSON names.
_TECH_PROPER_PHRASES = frozenset(
    {
        "api gateway",
        "pydantic ai",
        "fast api",
        "google gemini",
        "chroma db",
        "jira cloud",
        "github actions",
        "sprint planning",
        "sprint review",
        "read committed",
        "repeatable read",
        "snapshot isolation",
        "dead letter",
        "refresh token",
        "access token",
        "pull request",
        "code review",
        "smoke test",
        "unit test",
        "load test",
        "error rate",
        "status code",
        "team meeting",
        "sprint standup",
        "good morning",
        "action item",
        "team decision",
        "disaster recovery",
        "secret manager",
        "billing service",
        "staging cluster",
        "human approval",
        "privacy review",
        "enterprise testing",
        "release standup",
        "incident review",
        "production database",
        "on call",
        "data protection",
        "data governance",
        "service level",
        "key management",
        "rate limiter",
        "circuit breaker",
        "staging environment",
        "canary rollout",
    }
)

_HONORIFIC_PERSON_RE = re.compile(
    r"(?:آقای|خانم|مهندس|دکتر|استاد)\s+"
    r"(?!(?:با|در|تا|از|به|که|برای)\b)"
    r"([^\s،,:؛.!?\n()\[\]«»\"']+"
    r"(?:\s+(?!(?:با|در|تا|از|به|که|برای|ثبت|گزارش|تصمیم|فقط|هم)\b)[^\s،,:؛.!?\n()\[\]«»\"']{3,}){0,1})",
    re.UNICODE,
)

# Bilingual English/transliterated full name pattern (First Last)
_ENGLISH_FULLNAME_RE = re.compile(
    r"\b([A-Z][a-z]{2,}\s+[A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})?)\b"
)

# Common Persian standalone given/full names only captured in contextual or hybrid mode
_CONTEXTUAL_PERSIAN_NAME_RE = re.compile(
    r"(?:(?:به|از|با|توسط|شماره|ملی|کارت|ایمیل|حساب|آدرس)\s+)"
    r"((?:آقای|خانم|دکتر|مهندس)\s+[^\s،,:؛.!?\n]+"
    r"(?:\s+(?!(?:با|در|تا|از|به|که|برای|ثبت|گزارش)\b)[^\s،,:؛.!?\n]{3,})?)",
    re.UNICODE,
)

_PERSIAN_ADDRESS_RE = re.compile(
    r"(?:"
    r"(?:خیابان|خ\.|بلوار|میدان|کوچه|بن‌بست|بزرگراه)\s+[^\n.!?\]]{3,85}?"
    r"(?:،\s*(?:کوچه|پلاک|واحد|کد\s*پستی)\s*[^\n،؛.!?\]]{1,25})*"
    r"(?=\s*(?:با\s|ثبت|در\s|برای\s|[.!\n]|$))"
    r"|پلاک\s+[۰-۹0-9]{1,5}(?:\s*،\s*واحد\s*[۰-۹0-9]{1,4})?"
    r"|کد\s*پستی\s*[:：]?\s*[۰-۹0-9]{10}"
    r")",
    re.UNICODE,
)

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")

_API_KEY_RE = re.compile(
    r"(?:"
    r"\bAIza[0-9A-Za-z\-_]{20,}\b|"
    r"\bsk-[A-Za-z0-9\-_]{16,}\b|"
    r"\bgh[pousr]_[A-Za-z0-9]{16,}\b|"
    r"\bBearer\s+[A-Za-z0-9\-_.]{16,}\b"
    r")"
)

_IBAN_RE = re.compile(r"\bIR[0-9۰-۹٠-٩]{22,24}\b", re.IGNORECASE | re.UNICODE)

_INTL_IBAN_RE = re.compile(
    r"\b(?:DE|GB|FR|ES|NL|IT|IE|AT|BE|CH|SE|NO|DK|FI|PL|PT)[0-9]{2}[A-Z0-9]{11,26}\b"
)

_CARD_RE = re.compile(
    r"(?<![0-9۰-۹٠-٩])(?:[0-9۰-۹٠-٩]{4}[-\s]?){3}[0-9۰-۹٠-٩]{4}(?![0-9۰-۹٠-٩])",
    re.UNICODE,
)

_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?98|0|۰)?(?:9|۹)[0-9۰-۹٠-٩]{2}[-\s]?[0-9۰-۹٠-٩]{3}[-\s]?[0-9۰-۹٠-٩]{4}(?!\w)",
    re.UNICODE,
)

_INTL_PHONE_RE = re.compile(
    r"(?<!\w)(?:"
    r"\+1[-\s.]?\(?\d{3}\)?[-\s.]?\d{3}[-\s.]?\d{4}|"
    r"\+(?:44|49|33|31|34|39|353)[-\s.]?\d{2,4}[-\s.]?\d{3,4}[-\s.]?\d{3,4}"
    r")(?!\w)"
)

_ENGLISH_ADDRESS_RE = re.compile(
    r"\b\d{1,5}\s+[A-Z][a-zA-Z0-9.'\-]+(?:\s+[A-Z][a-zA-Z0-9.'\-]+){0,3}\s+"
    r"(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Drive|Dr|Lane|Ln|Terrace|Way)"
    r"(?:\s*,\s*(?:Suite|Apt|Unit|Floor|Ste)\s*[A-Za-z0-9\-]+)?\b"
)

_IP_RE = re.compile(
    r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"
)

_NATIONAL_ID_RE = re.compile(
    r"(?:کد\s*ملی|شناسه\s*ملی|national\s*id)\s*[:：]?\s*([0-9۰-۹٠-٩]{10})|"
    r"(?<![0-9۰-۹٠-٩])([0-9۰-۹٠-٩]{10})(?![0-9۰-۹٠-٩])",
    re.IGNORECASE | re.UNICODE,
)


def normalize_digits(text: str) -> str:
    return text.translate(_DIGIT_TRANS)


def is_valid_iran_national_id(raw_code: str) -> bool:
    """Validate 10-digit Iranian National ID (Code Melli) mod-11 checksum."""
    digits = re.sub(r"\D", "", normalize_digits(raw_code))
    if len(digits) != 10:
        return False
    if len(set(digits)) == 1:
        return False
    check = int(digits[9])
    total = sum(int(digits[i]) * (10 - i) for i in range(9)) % 11
    return (total < 2 and check == total) or (total >= 2 and check == 11 - total)


class PseudonymVault:
    """Per-session reversible pseudonym mapping for sensitive identifiers."""

    def __init__(self) -> None:
        self._raw_to_token: dict[str, str] = {}
        self._token_to_raw: dict[str, str] = {}
        self._counters: dict[str, int] = {}

    def get_or_create(self, entity_type: str, raw_value: str) -> str:
        key = normalize_digits(raw_value.strip())
        if key in self._raw_to_token:
            return self._raw_to_token[key]
        idx = self._counters.get(entity_type, 0) + 1
        self._counters[entity_type] = idx
        token = f"<{entity_type}_{idx}>"
        self._raw_to_token[key] = token
        self._token_to_raw[token] = raw_value.strip()
        return token

    def raw_values(self) -> list[str]:
        return list(self._token_to_raw.values())

    def rehydrate(self, text: str) -> str:
        out = text
        for token, raw in self._token_to_raw.items():
            out = out.replace(token, raw)
        return out


def _is_false_positive(entity_type: str, text: str, full_text: str, start: int) -> bool:
    cleaned = text.strip()
    if _TECH_FALSE_POSITIVE_RE.match(cleaned):
        return True
    if entity_type == "PERSON":
        if cleaned.lower() in _TECH_PROPER_PHRASES:
            return True
        if len(cleaned) <= 3:
            return True
    if entity_type == "NATIONAL_ID":
        window = full_text[max(0, start - 28) : start].lower()
        has_context = any(k in window for k in ("ملی", "national", "nid", "کد", "شناسه"))
        if not has_context and not is_valid_iran_national_id(cleaned):
            return True
    if entity_type == "IP_ADDRESS":
        # Ignore semantic versions matched by edge cases or loopback test markers if desired;
        # keep real external/private IPs flagged as PII.
        return False
    return False


def _detect_rule_candidates(
    text: str,
    *,
    contextual_filter: bool = True,
) -> tuple[list[PiiEntity], int]:
    """Run deterministic Persian-English PII rules and optionally filter false positives."""
    candidates: list[tuple[int, int, str, float, str]] = []
    filtered_count = 0

    def add_match(start: int, end: int, etype: str, conf: float, detector: str = "rule") -> None:
        nonlocal filtered_count
        snippet = text[start:end]
        if contextual_filter and _is_false_positive(etype, snippet, text, start):
            filtered_count += 1
            return
        candidates.append((start, end, etype, conf, detector))

    for m in _API_KEY_RE.finditer(text):
        add_match(m.start(), m.end(), "API_KEY", 0.98)

    for m in _EMAIL_RE.finditer(text):
        add_match(m.start(), m.end(), "EMAIL", 0.99)

    for m in _IBAN_RE.finditer(text):
        add_match(m.start(), m.end(), "IBAN", 0.97)

    for m in _INTL_IBAN_RE.finditer(text):
        add_match(m.start(), m.end(), "IBAN", 0.96)

    for m in _CARD_RE.finditer(text):
        add_match(m.start(), m.end(), "CARD", 0.95)

    for m in _PHONE_RE.finditer(text):
        add_match(m.start(), m.end(), "PHONE", 0.96)

    for m in _INTL_PHONE_RE.finditer(text):
        add_match(m.start(), m.end(), "PHONE", 0.95)

    for m in _NATIONAL_ID_RE.finditer(text):
        group_idx = 1 if m.group(1) else 2
        if m.group(group_idx):
            s, e = m.start(group_idx), m.end(group_idx)
            snippet = text[s:e]
            # Validate checksum in hybrid/filtered mode; rule_based keeps raw 10-digit heuristic
            if contextual_filter and not is_valid_iran_national_id(snippet):
                filtered_count += 1
                continue
            add_match(s, e, "NATIONAL_ID", 0.94)

    for m in _IP_RE.finditer(text):
        add_match(m.start(), m.end(), "IP_ADDRESS", 0.90)

    for m in _PERSIAN_ADDRESS_RE.finditer(text):
        add_match(m.start(), m.end(), "ADDRESS", 0.89)

    for m in _ENGLISH_ADDRESS_RE.finditer(text):
        add_match(m.start(), m.end(), "ADDRESS", 0.89)

    for m in _HONORIFIC_PERSON_RE.finditer(text):
        # Include the honorific + name span or just name span
        add_match(m.start(), m.end(), "PERSON", 0.91)

    for m in _ENGLISH_FULLNAME_RE.finditer(text):
        add_match(m.start(1), m.end(1), "PERSON", 0.86)

    return _resolve_overlaps(candidates, text), filtered_count


def _detect_contextual_llm_entities(
    text: str,
    *,
    llm_extractor: Callable[[str], list[dict]] | None = None,
) -> list[PiiEntity]:
    """Contextual PII extraction via configured LLM hook or deterministic contextual fallback."""
    if llm_extractor is not None:
        raw_items = llm_extractor(text)
        out: list[PiiEntity] = []
        for item in raw_items:
            val = str(item.get("text", "")).strip()
            etype = str(item.get("entity_type", "PERSON")).upper()
            if not val:
                continue
            pos = text.find(val)
            if pos >= 0:
                out.append(
                    PiiEntity(
                        entity_type=etype,
                        text=val,
                        start=pos,
                        end=pos + len(val),
                        placeholder="",
                        confidence=float(item.get("confidence", 0.88)),
                        detector="contextual_llm",
                    )
                )
        return out

    # Try live Gemini JSON extractor only when explicitly requested via env opt-in
    if os.getenv("GLASSLINE_USE_LIVE_PII_LLM", "0") == "1" and os.getenv("GOOGLE_API_KEY"):
        extracted = _try_gemini_pii_extract(text)
        if extracted:
            return extracted

    # Deterministic contextual NER simulation covering conversational phrases
    candidates: list[tuple[int, int, str, float, str]] = []
    for m in _CONTEXTUAL_PERSIAN_NAME_RE.finditer(text):
        candidates.append((m.start(1), m.end(1), "PERSON", 0.87, "contextual_llm"))
    for m in _HONORIFIC_PERSON_RE.finditer(text):
        candidates.append((m.start(), m.end(), "PERSON", 0.90, "contextual_llm"))
    for m in _ENGLISH_FULLNAME_RE.finditer(text):
        if m.group(1).lower() not in _TECH_PROPER_PHRASES:
            candidates.append((m.start(1), m.end(1), "PERSON", 0.84, "contextual_llm"))
    for m in _PERSIAN_ADDRESS_RE.finditer(text):
        candidates.append((m.start(), m.end(), "ADDRESS", 0.86, "contextual_llm"))
    for m in _ENGLISH_ADDRESS_RE.finditer(text):
        candidates.append((m.start(), m.end(), "ADDRESS", 0.86, "contextual_llm"))
    for m in _EMAIL_RE.finditer(text):
        candidates.append((m.start(), m.end(), "EMAIL", 0.95, "contextual_llm"))
    for m in _PHONE_RE.finditer(text):
        candidates.append((m.start(), m.end(), "PHONE", 0.92, "contextual_llm"))
    for m in _INTL_PHONE_RE.finditer(text):
        candidates.append((m.start(), m.end(), "PHONE", 0.91, "contextual_llm"))
    return _resolve_overlaps(candidates, text)


def _try_gemini_pii_extract(text: str) -> list[PiiEntity]:
    try:
        from google import genai  # type: ignore

        client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
        prompt = (
            "Extract sensitive PII spans from this Persian/English meeting text. "
            "Return JSON list of objects {entity_type, text} where entity_type is in "
            "[PERSON, PHONE, EMAIL, NATIONAL_ID, IBAN, CARD, ADDRESS, API_KEY, IP_ADDRESS].\n\n"
            f"{text[:4000]}"
        )
        resp = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
        raw = getattr(resp, "text", "") or ""
        start_idx = raw.find("[")
        end_idx = raw.rfind("]")
        if start_idx >= 0 and end_idx > start_idx:
            items = json.loads(raw[start_idx : end_idx + 1])
            found: list[PiiEntity] = []
            for item in items:
                span = str(item.get("text", "")).strip()
                etype = str(item.get("entity_type", "PERSON")).upper()
                idx = text.find(span) if span else -1
                if idx >= 0:
                    found.append(
                        PiiEntity(
                            entity_type=etype,
                            text=span,
                            start=idx,
                            end=idx + len(span),
                            placeholder="",
                            confidence=0.92,
                            detector="contextual_llm",
                        )
                    )
            return found
    except Exception:
        return []
    return []


def _resolve_overlaps(
    candidates: list[tuple[int, int, str, float, str]],
    text: str,
) -> list[PiiEntity]:
    """Sort spans by start ascending and longest length first, keeping non-overlapping spans."""
    ordered = sorted(candidates, key=lambda x: (x[0], -(x[1] - x[0]), -x[3]))
    kept: list[PiiEntity] = []
    last_end = -1
    for start, end, etype, conf, detector in ordered:
        if start < last_end or start >= end:
            continue
        kept.append(
            PiiEntity(
                entity_type=etype,
                text=text[start:end],
                start=start,
                end=end,
                placeholder="",
                confidence=conf,
                detector=detector,
            )
        )
        last_end = end
    return kept


def detect_pii_entities(
    text: str,
    *,
    mode: PrivacyMode = "hybrid",
    llm_extractor: Callable[[str], list[dict]] | None = None,
) -> tuple[list[PiiEntity], int]:
    """Detect PII entities under the selected strategy without mutating text."""
    if not text or mode == "baseline":
        return [], 0

    if mode == "rule_based":
        return _detect_rule_candidates(text, contextual_filter=False)

    if mode == "llm_based":
        return _detect_contextual_llm_entities(text, llm_extractor=llm_extractor), 0

    # hybrid: deterministic rules + contextual false-positive filter + contextual NER union
    rule_entities, filtered_count = _detect_rule_candidates(text, contextual_filter=True)
    ctx_entities = _detect_contextual_llm_entities(text, llm_extractor=llm_extractor)
    merged: list[tuple[int, int, str, float, str]] = [
        (e.start, e.end, e.entity_type, e.confidence, "hybrid") for e in rule_entities
    ]
    for c in ctx_entities:
        merged.append((c.start, c.end, c.entity_type, c.confidence, "hybrid"))
    return _resolve_overlaps(merged, text), filtered_count


def protect_text(
    text: str,
    *,
    mode: PrivacyMode = "hybrid",
    vault: PseudonymVault | None = None,
    llm_extractor: Callable[[str], list[dict]] | None = None,
) -> tuple[str, PrivacyReport]:
    """Redact or pseudonymise PII in text and return (protected_text, PrivacyReport)."""
    t0 = time.perf_counter()
    if not text or mode == "baseline":
        return text, PrivacyReport(
            mode=mode,
            entities_detected=0,
            entities_masked=0,
            false_positives_filtered=0,
            entity_counts={},
            entities=[],
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    active_vault = vault or PseudonymVault()
    entities, filtered_count = detect_pii_entities(text, mode=mode, llm_extractor=llm_extractor)

    parts: list[str] = []
    cursor = 0
    counts: dict[str, int] = {}
    annotated: list[PiiEntity] = []

    for ent in entities:
        parts.append(text[cursor : ent.start])
        if mode == "rule_based":
            replacement = f"[MASKED:{ent.entity_type}]"
        else:
            replacement = active_vault.get_or_create(ent.entity_type, ent.text)
        parts.append(replacement)
        cursor = ent.end
        counts[ent.entity_type] = counts.get(ent.entity_type, 0) + 1
        annotated.append(
            PiiEntity(
                entity_type=ent.entity_type,
                text=ent.text,
                start=ent.start,
                end=ent.end,
                placeholder=replacement,
                confidence=ent.confidence,
                detector=ent.detector,
            )
        )

    parts.append(text[cursor:])
    protected_text = "".join(parts)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    report = PrivacyReport(
        mode=mode,
        entities_detected=len(annotated),
        entities_masked=len(annotated),
        false_positives_filtered=filtered_count,
        leakage_count=0,
        entity_counts=counts,
        entities=annotated,
        latency_ms=elapsed_ms,
    )
    return protected_text, report


def detect_pii_leakage(
    generated_text: str,
    raw_identifiers: Iterable[str],
) -> tuple[int, list[str]]:
    """Check whether any raw sensitive identifier leaked verbatim into generated output."""
    if not generated_text:
        return 0, []
    norm_output = normalize_digits(generated_text)
    leaked: list[str] = []
    seen: set[str] = set()
    for raw in raw_identifiers:
        cleaned = str(raw or "").strip()
        if len(cleaned) < 4:
            continue
        norm_raw = normalize_digits(cleaned)
        if norm_raw in seen:
            continue
        if cleaned in generated_text or norm_raw in norm_output:
            seen.add(norm_raw)
            leaked.append(cleaned)
    return len(leaked), leaked
