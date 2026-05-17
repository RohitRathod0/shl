"""
Extract FilterCriteria from conversation history.

Uses a heuristic-first strategy, then falls back to an LLM extraction call.
On any failure it returns an empty FilterCriteria so retrieval still runs.
"""

from __future__ import annotations

import json

import structlog
from langchain_core.messages import HumanMessage

from agent.prompts.criteria_prompt import CRITERIA_EXTRACTION_PROMPT
from retrieval.hard_filter import FilterCriteria

logger = structlog.get_logger(__name__)

SENIORITY_TO_JOB_LEVELS: dict[str, list[str]] = {
    "Entry-Level": ["Entry-Level"],
    "Graduate": ["Graduate", "Entry-Level"],
    "Mid-Professional": ["Mid-Professional", "Graduate"],
    "Professional Individual Contributor": ["Professional Individual Contributor", "Mid-Professional"],
    "Supervisor": ["Supervisor", "Front Line Manager"],
    "Front Line Manager": ["Front Line Manager", "Supervisor"],
    "Manager": ["Manager", "Front Line Manager"],
    "Director": ["Director", "Manager", "Executive"],
    "Executive": ["Executive", "Director"],
    "General Population": ["General Population"],
}

ASSESSMENT_TYPE_TO_CODE: dict[str, list[str]] = {
    "personality": ["P"],
    "cognitive": ["A"],
    "ability": ["A"],
    "knowledge": ["K"],
    "skills": ["K"],
    "simulation": ["S"],
    "situational judgment": ["B"],
    "biodata": ["B"],
    "competency": ["C"],
    "development": ["D"],
    "360": ["D"],
    "exercise": ["E"],
}

LANGUAGE_VARIANTS: list[tuple[set[str], str]] = [
    ({"english (usa)", "english usa", "american english", "us english", "usa"}, "English (USA)"),
    ({"uk english", "british english", "english (uk)", "united kingdom"}, "English (UK)"),
    ({"english international", "international english"}, "English International"),
    ({"english (australia)", "australian english", "australia"}, "English (Australia)"),
    ({"english (canada)", "canadian english", "english canada"}, "English (Canada)"),
    ({"latin american spanish"}, "Latin American Spanish"),
]

BASE_LANGUAGE_KEYWORDS: dict[str, str] = {
    "english": "English",
    "hindi": "Hindi",
    "spanish": "Spanish",
    "french": "French",
    "german": "German",
    "arabic": "Arabic",
    "mandarin": "Chinese Simplified",
    "cantonese": "Chinese Simplified",
    "portuguese": "Portuguese",
    "italian": "Italian",
    "japanese": "Japanese",
    "korean": "Korean",
}


def _format_conversation(messages: list[dict]) -> str:
    """Format conversation history as plain text for the extraction prompt."""
    parts: list[str] = []
    for msg in messages:
        role = msg.get("role", "user").capitalize()
        content = msg.get("content", "")
        parts.append(f"{role}: {content}")
    return "\n".join(parts)


def _extract_languages_from_text(text: str) -> list[str]:
    """Extract explicit language constraints without calling the LLM."""
    required_languages: list[str] = []
    seen: set[str] = set()

    for variants, canonical in LANGUAGE_VARIANTS:
        if any(variant in text for variant in variants) and canonical not in seen:
            required_languages.append(canonical)
            seen.add(canonical)

    for keyword, canonical in BASE_LANGUAGE_KEYWORDS.items():
        if keyword in text and canonical not in seen:
            required_languages.append(canonical)
            seen.add(canonical)

    return required_languages


def _heuristic_criteria(messages: list[dict]) -> dict | None:
    """Fast keyword-based criteria extraction with no LLM call."""
    text = " ".join(
        m.get("content", "") for m in messages if m.get("role") == "user"
    ).lower()

    seniority: str | None = None
    if any(kw in text for kw in ["cxo", "c-suite", "c suite", "ceo", "cfo", "coo", "cto", "vp ", "vice president", "svp", "evp"]):
        seniority = "Executive"
    elif any(kw in text for kw in ["director", "director-level", "director level"]):
        seniority = "Director"
    elif any(kw in text for kw in ["senior manager", "head of", "department head"]):
        seniority = "Manager"
    elif any(kw in text for kw in ["manager", "team lead", "team leader", "people manager"]):
        seniority = "Manager"
    elif any(kw in text for kw in ["supervisor", "front line manager", "frontline manager"]):
        seniority = "Supervisor"
    elif any(kw in text for kw in ["graduate", "fresh graduate", "campus", "university hire", "trainee"]):
        seniority = "Graduate"
    elif any(kw in text for kw in ["entry level", "entry-level", "junior", "volume hiring", "high volume", "bulk hiring"]):
        seniority = "Entry-Level"
    elif any(kw in text for kw in ["senior", "experienced", "specialist", "15 years", "10 years", "20 years"]):
        seniority = "Professional Individual Contributor"
    elif any(kw in text for kw in ["mid level", "mid-level", "associate"]):
        seniority = "Mid-Professional"

    assessment_types: list[str] = []
    if any(kw in text for kw in ["personality", "behaviour", "behavioral", "opq", "values", "work style"]):
        assessment_types.append("personality")
    if any(kw in text for kw in ["cognitive", "numerical", "verbal", "inductive", "reasoning", "ability", "aptitude"]):
        assessment_types.append("cognitive")
    if any(kw in text for kw in ["java", "python", "sql", "javascript", "knowledge test", "technical test", "coding"]):
        assessment_types.append("knowledge")
    if any(kw in text for kw in ["simulation", "work simulation", "realistic job preview"]):
        assessment_types.append("simulation")
    if any(kw in text for kw in ["situational", "sjt", "scenario", "judgement", "judgment"]):
        assessment_types.append("situational judgment")

    required_languages = _extract_languages_from_text(text)

    if seniority or assessment_types or required_languages:
        result: dict = {
            "seniority": seniority,
            "assessment_types": assessment_types,
        }
        if required_languages:
            result["languages"] = required_languages
            if len(required_languages) == 1:
                result["language"] = required_languages[0]
        return result
    return None


def extract_criteria(messages: list[dict], llm) -> FilterCriteria:
    """Extract structured FilterCriteria from the conversation history."""
    heuristic_result = _heuristic_criteria(messages)
    if heuristic_result is not None:
        logger.debug("Criteria extracted via heuristic", result=heuristic_result)
        return _map_to_filter_criteria(heuristic_result)

    conversation_text = _format_conversation(messages)
    prompt_text = CRITERIA_EXTRACTION_PROMPT + "\n" + conversation_text

    try:
        response = llm.invoke([HumanMessage(content=prompt_text)])
        raw_json = response.content.strip()
        if raw_json.startswith("```"):
            lines = raw_json.split("\n")
            raw_json = "\n".join(lines[1:-1])

        extracted = json.loads(raw_json)
        logger.debug("Criteria extracted via LLM")
    except Exception as exc:  # noqa: BLE001
        logger.warning("Criteria extraction (LLM) failed - returning empty criteria", error=str(exc))
        return FilterCriteria()

    return _map_to_filter_criteria(extracted)


def _map_to_filter_criteria(data: dict) -> FilterCriteria:
    """Map extracted JSON to a FilterCriteria object."""
    try:
        job_levels: list[str] = []
        seniority = data.get("seniority")
        if seniority and seniority in SENIORITY_TO_JOB_LEVELS:
            job_levels = SENIORITY_TO_JOB_LEVELS[seniority]

        required_languages: list[str] = []
        languages = data.get("languages", [])
        if isinstance(languages, list):
            required_languages = [str(language) for language in languages if str(language).strip()]
        elif languages:
            required_languages = [str(languages)]

        language = data.get("language")
        if language and not required_languages:
            required_languages = [str(language)]

        test_type_codes: list[str] = []
        seen_codes: set[str] = set()
        for atype in data.get("assessment_types", []):
            codes = ASSESSMENT_TYPE_TO_CODE.get(str(atype).lower(), [])
            for code in codes:
                if code not in seen_codes:
                    test_type_codes.append(code)
                    seen_codes.add(code)

        max_duration = data.get("max_duration_minutes")
        if max_duration is not None:
            try:
                max_duration = int(max_duration)
            except (TypeError, ValueError):
                max_duration = None

        criteria = FilterCriteria(
            job_levels=job_levels,
            required_languages=required_languages,
            test_type_codes=test_type_codes,
            max_duration_minutes=max_duration,
        )

        logger.debug(
            "Criteria extracted",
            job_levels=job_levels,
            languages=required_languages,
            type_codes=test_type_codes,
            max_duration=max_duration,
        )
        return criteria
    except Exception as exc:  # noqa: BLE001
        logger.warning("Criteria mapping failed", error=str(exc))
        return FilterCriteria()
