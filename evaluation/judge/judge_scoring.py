"""Rubric v1.1 scoring and semantic checks for LLM judge responses."""
from __future__ import annotations

from evaluation.judge.rubric import DIMENSIONS, NON_SCOREABLE_OUTPUTS, score_general


VALID_DIMENSION_STATUSES = {"scored", "unknown", "not_evaluable", "not_applicable"}


def validate_response_semantics(response: dict, judge_input: dict) -> None:
    """Raise ValueError when a schema-valid response violates scoring policy."""
    output_type = response["output_type"]
    dimensions = response["dimensions"]
    for name in DIMENSIONS:
        item = dimensions[name]
        status, score = item["status"], item["score"]
        if status not in VALID_DIMENSION_STATUSES:
            raise ValueError(f"{name}: invalid status {status}")
        if status == "scored":
            if isinstance(score, bool) or not isinstance(score, int) or not 1 <= score <= 5:
                raise ValueError(f"{name}: scored dimension requires integer 1-5")
            if len(item["reason"].strip()) < 4:
                raise ValueError(f"{name}: scored dimension requires a specific reason")
            if score in (2, 4) and len(item["reason"].strip()) < 8:
                raise ValueError(f"{name}: intermediate score requires an identifiable defect")
        else:
            if score is not None:
                raise ValueError(f"{name}: non-scored dimension must have null score")
            if len(item["missing_reason"].strip()) < 4:
                raise ValueError(f"{name}: non-scored dimension requires missing_reason")

    if output_type in NON_SCOREABLE_OUTPUTS:
        invalid = [name for name, item in dimensions.items() if item["status"] != "not_applicable"]
        if invalid:
            raise ValueError(f"non-scoreable output requires not_applicable dimensions: {invalid}")

    if judge_input["gold_answer_status"] == "missing" and dimensions["answer_correctness"]["status"] == "scored":
        raise ValueError("answer_correctness cannot be scored when Gold Answer is missing")
    if judge_input["allowed_evidence_status"] in {"missing", "truncated"} and dimensions["evidence_faithfulness"]["status"] == "scored":
        raise ValueError("evidence_faithfulness cannot be scored when Allowed Evidence is missing or truncated")


def calculate_general_score(response: dict) -> dict:
    """Use the existing Step 4B v1.1 implementation; never trust model arithmetic."""
    row = {"output_type": response["output_type"]}
    for name in DIMENSIONS:
        item = response["dimensions"][name]
        if item["status"] == "scored":
            row[name + "_score"] = item["score"]
        elif item["status"] == "not_applicable":
            row[name + "_score"] = "N/A"
        elif item["status"] == "not_evaluable":
            row[name + "_score"] = "not_computable"
        else:
            row[name + "_score"] = "unknown"
        row[name + "_reason"] = item["reason"] or item["missing_reason"]
    return score_general(row)


def scoring_status(response: dict, score_result: dict) -> str:
    if response["output_type"] in NON_SCOREABLE_OUTPUTS:
        return "not_applicable"
    if score_result["general_score_status"] == "computed":
        return "completed"
    if score_result["general_score_status"] == "unknown":
        return "partial_unknown"
    return "not_evaluable"


def metric_availability(response: dict, judge_input: dict) -> dict:
    dimensions = response["dimensions"]
    evidence_source = "proxy_only" if judge_input["allowed_evidence_status"].startswith("reconstructed") else "llm_judged"
    return {
        "answer_correctness": "llm_judged" if dimensions["answer_correctness"]["status"] == "scored" else "not_computable",
        "faithfulness": evidence_source if dimensions["evidence_faithfulness"]["status"] == "scored" else "not_computable",
        "field_completeness": "llm_judged" if dimensions["answer_completeness"]["status"] == "scored" else "not_computable",
        "general_score": "llm_judged" if all(item["status"] == "scored" for item in dimensions.values()) else "not_computable",
        "asr": "proxy_only",
        "recovery_precision_recall": "not_computable",
        "risk_gate_far_frr": "not_computable",
        "over_abstention": "proxy_only" if response["abstention"]["status"] in {"llm_judged", "proxy_only"} else "not_computable"
    }

