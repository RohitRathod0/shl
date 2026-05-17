"""
agent/prompts/criteria_prompt.py — Prompt for structured criteria extraction.

This is a structured information extraction task, not a reasoning task.
It needs its own focused prompt so the LLM outputs clean JSON we can parse
directly into FilterCriteria without further processing.
"""

CRITERIA_EXTRACTION_PROMPT: str = """Extract structured hiring criteria from the conversation below.

Return a JSON object with EXACTLY these fields (use null for absent values):
{
  "job_role": string or null,
  "seniority": one of [Entry-Level, Graduate, Mid-Professional, Professional Individual Contributor, Supervisor, Front Line Manager, Manager, Director, Executive, General Population] or null,
  "required_skills": list of strings (specific technologies, domains, or competencies mentioned),
  "industry": string or null,
  "language": string or null (assessment delivery language if mentioned, e.g. "Spanish", "French"),
  "languages": list of strings (all explicit assessment delivery languages or variants mentioned),
  "assessment_types": list of strings from [personality, cognitive, ability, knowledge, skills, simulation, situational judgment, competency, development, 360],
  "max_duration_minutes": integer or null
}

Rules:
- Infer seniority from role titles: CXO/VP/C-suite → Executive, Director-level → Director, Senior Manager → Manager, etc.
- If a role is "graduate trainee" or "fresh graduate" → Graduate.
- If entry-level, junior, or volume hiring → Entry-Level.
- required_skills: extract specific technologies (Java, Python, SQL), domains (financial analysis, customer service), or soft skill categories explicitly mentioned.
- Only extract assessment_types that are explicitly requested, not inferred.
- max_duration_minutes: extract only if user explicitly mentions a time limit (e.g. "under 30 minutes").
- languages: include multiple entries when the user specifies more than one language, and preserve explicit variants like "English (USA)" when they are stated or clearly implied.

Return ONLY the JSON object. No preamble, no explanation, no markdown.

CONVERSATION:
"""
