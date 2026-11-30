"""Scoring utilities for the four-dimension method-blind rubric."""
from __future__ import annotations

DIMENSIONS = {
    "answer_correctness": 0.35,
    "evidence_faithfulness": 0.30,
    "answer_completeness": 0.20,
    "task_relevance_clarity": 0.15,
}
MISSING_STATES = {"N/A", "unknown", "not_computable", "unresolved", None, ""}
NON_SCOREABLE_OUTPUTS = {"pure_abstention", "explanatory_abstention", "invalid_or_failed"}


def validate_weights(weights: dict[str, float] = DIMENSIONS) -> None:
    if set(weights) != set(DIMENSIONS):
        raise ValueError("Rubric must contain exactly the four configured dimensions")
    if abs(sum(weights.values()) - 1.0) > 1e-12:
        raise ValueError("Rubric weights must sum to 1")
    if any(not isinstance(v, (int, float)) or v <= 0 for v in weights.values()):
        raise ValueError("Rubric weights must be positive numbers")


def _score_key(dimension: str) -> str:
    return dimension + "_score"


def score_general(row: dict, weights: dict[str, float] = DIMENSIONS) -> dict:
    """Return a normalized score when every required dimension is available."""
    validate_weights(weights)
    if row.get("output_type") in NON_SCOREABLE_OUTPUTS:
        return {"general_score": None, "general_score_status": "N/A", "missing_dimensions": list(DIMENSIONS)}

    missing: list[str] = []
    values: dict[str, int] = {}
    for dimension in DIMENSIONS:
        value = row.get(_score_key(dimension))
        if value in MISSING_STATES:
            missing.append(dimension)
            continue
        if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 5:
            raise ValueError(f"{dimension} score must be an integer from 1 to 5 or an allowed missing state")
        reason = str(row.get(dimension + "_reason", "")).strip()
        if not reason:
            raise ValueError(f"{dimension} requires a scoring reason")
        if value in (2, 4) and len(reason) < 4:
            raise ValueError(f"{dimension} score {value} requires an explicit intermediate-score reason")
        values[dimension] = value

    if missing:
        statuses = {row.get(_score_key(d)) for d in missing}
        status = "unresolved" if "unresolved" in statuses else "not_computable" if "not_computable" in statuses else "unknown"
        return {"general_score": None, "general_score_status": status, "missing_dimensions": missing}

    score = 100.0 * sum(weights[d] * (values[d] - 1) / 4.0 for d in DIMENSIONS)
    return {"general_score": round(score, 6), "general_score_status": "computed", "missing_dimensions": []}


def apply_general_score(row: dict) -> dict:
    out = dict(row)
    out.update(score_general(row))
    return out
