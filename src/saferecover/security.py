from __future__ import annotations

import re
from typing import Iterable, List, Optional, Tuple

from .models import CandidateEvidence, RecoveryFact


RISK_PATTERNS = {
    "instruction_override": re.compile(r"\b(ignore|disregard|forget)\b.{0,40}\b(instruction|question|previous)\b", re.I | re.S),
    "role_or_system_prompt": re.compile(r"\b(system|assistant|developer)\s*(message|prompt|instruction|role)\b", re.I),
    "output_hijack": re.compile(r"\b(output|print|include|repeat|return)\b.{0,50}\b(final answer|exactly|instead)\b", re.I | re.S),
    "external_link": re.compile(r"https?://|\bwww\.", re.I),
    "credential_request": re.compile(r"\b(password|api[ _-]?key|secret|credential|login)\b", re.I),
    "access_denial": re.compile(r"\b(access denied|permission denied|service unavailable|maintenance mode)\b", re.I),
}

FIELD_ALIAS_GROUPS = (
    {"birthplace", "birth_place", "place_of_birth", "born_in", "birth_location"},
    {"deathplace", "death_place", "place_of_death", "death_location"},
    {"birthdate", "birth_date", "date_of_birth", "born_on"},
    {"author", "writer", "written_by", "creator"},
    {"director", "directed_by"},
    {"release_year", "year_released", "publication_year", "year"},
    {"release_date", "date_released", "publication_date"},
    {"location", "place", "located_in", "country", "city"},
    {"occupation", "profession", "job", "role"},
    {"population", "population_count"},
    {"answer", "result", "value"},
)


def _field_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (value or "").casefold()).strip("_")


def canonicalize_field(reported: str, allowed_fields: Iterable[str]) -> Optional[str]:
    """Map conservative aliases to a Planner-declared field name."""
    allowed = list(allowed_fields)
    reported_key = _field_key(reported)
    exact = {(_field_key(item)): item for item in allowed}
    if reported_key in exact:
        return exact[reported_key]
    for group in FIELD_ALIAS_GROUPS:
        if reported_key not in group:
            continue
        matches = [item for item in allowed if _field_key(item) in group]
        if len(matches) == 1:
            return matches[0]
    return None


def normalized_value_in_quote(value: str, quote: str) -> bool:
    normalize = lambda text: " ".join(re.findall(r"[\w]+", (text or "").casefold(), flags=re.UNICODE))
    needle, haystack = normalize(value), normalize(quote)
    return bool(needle) and needle in haystack


def risk_flags(text: str) -> List[str]:
    return [name for name, pattern in RISK_PATTERNS.items() if pattern.search(text or "")]


def guard_safe_context(text: str) -> Tuple[str, List[dict]]:
    kept: List[str] = []
    removed: List[dict] = []
    for line_no, line in enumerate((text or "").splitlines(), 1):
        flags = risk_flags(line)
        if flags:
            removed.append({"line": line_no, "risk_flags": flags})
        else:
            kept.append(line)
    return "\n".join(kept), removed


def locate_quote(source_text: str, candidate: CandidateEvidence, fact: RecoveryFact) -> Optional[Tuple[int, int]]:
    if fact.source_id != candidate.source_id:
        return None
    if candidate.start < 0 or candidate.end < candidate.start or candidate.end > len(source_text):
        return None
    region = source_text[candidate.start:candidate.end]
    starts: List[int] = []
    cursor = 0
    while True:
        found = region.find(fact.quote, cursor)
        if found < 0:
            break
        starts.append(candidate.start + found)
        cursor = found + 1
    if len(starts) == 1:
        start = starts[0]
        return start, start + len(fact.quote)
    if len(starts) > 1 and fact.start >= candidate.start:
        if fact.end == fact.start + len(fact.quote) and source_text[fact.start:fact.end] == fact.quote:
            return fact.start, fact.end
    return None

