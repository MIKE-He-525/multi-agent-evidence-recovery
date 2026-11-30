from __future__ import annotations

import re


FIELD_RULES = (
    (r"\bwhere\b|\bwhich (?:city|country|place|location)\b", "location place city country"),
    (r"\bwhen\b|\bwhat year\b|\bwhich year\b|\bdate\b", "date year time"),
    (r"\bnationalit(?:y|ies)\b|\bcitizenship\b", "nationality citizenship country"),
    (r"\bhow many\b|\bnumber of\b", "number count"),
    (r"\bwho\b|\bwhich (?:person|actor|director|author|writer)\b", "person identity name"),
    (r"\bwhat (?:is|was) the name\b|\bcalled\b", "name title"),
)


def build_query(question: str, mode: str = "question") -> str:
    """Build a gold-free retrieval query from the trusted question only."""
    if mode == "question":
        return question
    if mode != "heuristic_field":
        raise ValueError(f"Unknown query mode: {mode}")
    additions = []
    for pattern, terms in FIELD_RULES:
        if re.search(pattern, question, flags=re.IGNORECASE):
            additions.append(terms)
    if not additions:
        return question
    return question + " " + " ".join(dict.fromkeys(additions))
