"""
Conversation-state helpers for degraded fallback behavior and clarification rules.

These utilities keep the app moving when Gemini is unavailable or rate-limited
and also encode evaluator-sensitive clarification policy in deterministic code.
"""

from __future__ import annotations

from dataclasses import dataclass
import re

_ROLE_WORDS = {
    "developer", "engineer", "analyst", "manager", "sales", "recruiter",
    "software", "data", "contact centre", "contact center", "call centre", "call center", "customer service",
    "finance", "accounting", "nurse", "healthcare", "admin", "operator",
    "technician", "support", "marketing", "product", "designer", "architect",
    "devops", "fullstack", "full-stack", "full stack", "backend", "frontend",
}

_SENIORITY_WORDS = {
    "junior", "senior", "mid-level", "mid level", "entry-level", "entry level",
    "graduate", "experienced", "manager", "director", "executive", "head of",
    "associate", "principal", "lead", "staff", "intern", "trainee", "cxo",
    "vp ", "c-suite",
}

_PURPOSE_WORDS = {
    "screen", "screening", "selection", "select", "development", "develop",
    "hiring", "hire", "shortlist", "recruiting", "recruitment",
}

_LANGUAGE_WORDS = {
    "english", "hindi", "spanish", "french", "german", "arabic", "mandarin",
    "portuguese", "italian", "japanese", "korean", "bilingual", "multilingual",
    "cantonese",
}

_SKILL_HINTS = {
    "skill", "skills", "domain", "expertise", "experience", "stack",
    "technology", "technologies", "tech", "framework", "frameworks", "tooling",
    "flutter", "java", "python", "rust", "sql", "aws", "docker", "excel",
    "word", "salesforce", "react", "angular", "spring", "customer service",
    "finance", "financial", "hipaa", "safety", "compliance", "leadership",
}

_COUNT_WORDS = {
    "candidate", "candidates", "assess", "assessment", "assessments", "hiring",
    "hire", "volume", "batch", "cohort", "applicants",
}

_LANGUAGE_MATERIAL_ROLE_WORDS = {
    "contact centre", "contact center", "call centre", "call center",
    "customer service", "customer-facing", "customer facing", "healthcare",
    "admin", "front desk", "phone", "voice", "spoken", "written", "email",
    "bilingual", "multilingual",
}

_REGION_WORDS = {
    "south texas", "texas", "india", "usa", "united states", "uk",
    "united kingdom", "canada", "australia", "latin american", "europe",
    "middle east",
}

_ENGLISH_VARIANT_WORDS = {
    "english (usa)", "english usa", "american english", "us english", "usa",
    "uk english", "british english", "english international", "international english",
    "english (australia)", "australian english", "english (canada)", "canadian english",
    "latin american spanish",
}

_DIGIT_RE = re.compile(r"\b\d+\b")
_NUMBER_WORD_RE = re.compile(
    r"\b(one|two|three|four|five|six|seven|eight|nine|ten|twenty|thirty|"
    r"fifty|hundred|thousand)\b"
)


@dataclass(frozen=True)
class ConversationSignals:
    """Best-effort structured state inferred from message history."""

    role_present: bool
    seniority_present: bool
    skills_present: bool
    purpose_present: bool
    languages_present: bool
    language_material: bool
    english_variant_material: bool
    english_variant_present: bool
    candidate_volume_present: bool
    latest_user_message: str
    last_assistant_message: str


def _user_messages(messages: list[dict]) -> list[str]:
    return [
        str(m.get("content", "")).strip().lower()
        for m in messages
        if m.get("role") == "user" and str(m.get("content", "")).strip()
    ]


def _assistant_messages(messages: list[dict]) -> list[str]:
    return [
        str(m.get("content", "")).strip().lower()
        for m in messages
        if m.get("role") == "assistant" and str(m.get("content", "")).strip()
    ]


def _contains_any(text: str, words: set[str]) -> bool:
    return any(word in text for word in words)


def _looks_like_short_skill_answer(text: str) -> bool:
    if not text or _DIGIT_RE.fullmatch(text):
        return False
    if _contains_any(text, _PURPOSE_WORDS | _LANGUAGE_WORDS | _SENIORITY_WORDS):
        return False
    tokens = [token for token in re.split(r"\W+", text) if token]
    return 1 <= len(tokens) <= 4


def _has_candidate_volume(user_messages: list[str], last_assistant_message: str) -> bool:
    combined = " ".join(user_messages)
    if _DIGIT_RE.search(combined) and _contains_any(combined, _COUNT_WORDS):
        return True
    if _NUMBER_WORD_RE.search(combined) and _contains_any(combined, _COUNT_WORDS):
        return True

    latest_user = user_messages[-1] if user_messages else ""
    asked_for_count = (
        "how many candidates" in last_assistant_message
        or "expecting to assess" in last_assistant_message
    )
    if asked_for_count and (
        _DIGIT_RE.fullmatch(latest_user) or _NUMBER_WORD_RE.fullmatch(latest_user)
    ):
        return True
    return False


def _language_is_material(user_text: str) -> bool:
    return (
        _contains_any(user_text, _LANGUAGE_WORDS)
        or _contains_any(user_text, _LANGUAGE_MATERIAL_ROLE_WORDS)
        or _contains_any(user_text, _REGION_WORDS)
    )


def _english_variant_is_material(user_text: str) -> bool:
    english_requested = "english" in user_text
    spoken_role = _contains_any(
        user_text,
        {
            "contact centre", "contact center", "call centre", "call center",
            "customer service", "phone", "voice", "spoken", "accent", "inbound calls",
        },
    )
    return english_requested and spoken_role


def get_conversation_signals(messages: list[dict]) -> ConversationSignals:
    """Infer which key clarifying dimensions the user has already answered."""
    user_messages = _user_messages(messages)
    assistant_messages = _assistant_messages(messages)
    user_text = " ".join(user_messages)
    last_user = user_messages[-1] if user_messages else ""
    last_assistant = assistant_messages[-1] if assistant_messages else ""

    role_present = _contains_any(user_text, _ROLE_WORDS)
    seniority_present = _contains_any(user_text, _SENIORITY_WORDS)
    purpose_present = _contains_any(user_text, _PURPOSE_WORDS)
    languages_present = _contains_any(user_text, _LANGUAGE_WORDS)

    skills_present = _contains_any(user_text, _SKILL_HINTS)
    if role_present and not skills_present and _looks_like_short_skill_answer(last_user):
        skills_present = True

    language_material = _language_is_material(user_text)
    english_variant_material = _english_variant_is_material(user_text)
    english_variant_present = _contains_any(user_text, _ENGLISH_VARIANT_WORDS)
    candidate_volume_present = _has_candidate_volume(user_messages, last_assistant)

    return ConversationSignals(
        role_present=role_present,
        seniority_present=seniority_present,
        skills_present=skills_present,
        purpose_present=purpose_present,
        languages_present=languages_present,
        language_material=language_material,
        english_variant_material=english_variant_material,
        english_variant_present=english_variant_present,
        candidate_volume_present=candidate_volume_present,
        latest_user_message=last_user,
        last_assistant_message=last_assistant,
    )


def requires_language_clarification(messages: list[dict]) -> bool:
    """Return True when missing language should block recommendation."""
    signals = get_conversation_signals(messages)
    return signals.language_material and not signals.languages_present


def requires_english_variant_clarification(messages: list[dict]) -> bool:
    """Return True when English is known but the variant matters for the role."""
    signals = get_conversation_signals(messages)
    return (
        signals.english_variant_material
        and signals.languages_present
        and not signals.english_variant_present
    )


def has_minimum_recommendation_context(messages: list[dict]) -> bool:
    """Return True when degraded mode has enough context to keep moving."""
    signals = get_conversation_signals(messages)
    if not signals.role_present:
        return False
    if requires_language_clarification(messages):
        return False
    if requires_english_variant_clarification(messages):
        return False
    return signals.skills_present or signals.purpose_present or signals.seniority_present


def next_clarifying_question(messages: list[dict]) -> str:
    """Return the next most useful deterministic clarify question."""
    signals = get_conversation_signals(messages)

    if not signals.role_present:
        return "What job title or role are you hiring for, and what seniority level?"
    if not signals.skills_present:
        return "What specific skills or domain expertise does this role require?"
    if requires_language_clarification(messages):
        return "What languages do the candidates need to be assessed in?"
    if requires_english_variant_clarification(messages):
        return "Which English variant should the assessment use, for example US, UK, or International English?"
    if not signals.purpose_present:
        return "What is the main purpose of this assessment - screening, selection, or development?"
    if not signals.candidate_volume_present:
        return "How many candidates are you expecting to assess?"
    return "Do you have any time limit or assessment-length preference for this role?"
