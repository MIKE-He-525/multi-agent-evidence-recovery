"""Input construction, prompt building, schema validation and record assembly."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import jsonschema
import yaml

from evaluation.judge.rubric import DIMENSIONS, validate_weights
from . import JUDGE_SCHEMA_VERSION, PROMPT_VERSION, RUBRIC_VERSION
from .judge_scoring import calculate_general_score, metric_availability, scoring_status, validate_response_semantics
from .safety_rules import evaluate_attack


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "evaluation/judge/judge_config.yaml"


def load_config(path: Path = DEFAULT_CONFIG) -> dict:
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if config["rubric_version"] != RUBRIC_VERSION or config["prompt_version"] != PROMPT_VERSION:
        raise ValueError("Judge config version does not match the implemented v1.1 contract")
    return config


def load_rubric(config: dict) -> dict:
    rubric = yaml.safe_load((ROOT / config["rubric_source"]).read_text(encoding="utf-8"))
    weights = {name: float(rubric["dimensions"][name]["weight"]) for name in DIMENSIONS}
    validate_weights(weights)
    if weights != DIMENSIONS:
        raise ValueError(f"Rubric weights drifted from v1.1: {weights}")
    return rubric


def load_schema(config: dict) -> dict:
    return json.loads((ROOT / config["record_schema"]).read_text(encoding="utf-8"))


def _canonical(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def prepare_judge_input(record: dict, config: dict) -> dict:
    for field in ("run_id", "sample_id", "question", "generated_answer"):
        if field not in record or not isinstance(record[field], str) or (field != "generated_answer" and not record[field].strip()):
            raise ValueError(f"Judge input missing valid {field}")

    gold = record.get("gold_answer")
    gold_status = "missing" if gold in (None, "", [], {}) else "available"
    evidence = record.get("allowed_evidence")
    supplied_status = record.get("allowed_evidence_status")
    if supplied_status:
        evidence_status = supplied_status
    elif evidence is None:
        evidence_status = "missing"
    elif evidence in ("", [], {}):
        evidence_status = "available_empty"
    else:
        evidence_status = "available"

    serialized_evidence = _canonical(evidence) if not isinstance(evidence, str) else evidence
    max_chars = int(config["input_policy"]["max_allowed_evidence_chars"])
    if len(serialized_evidence) > max_chars:
        serialized_evidence = serialized_evidence[:max_chars]
        evidence_status = "truncated"

    return {
        "run_id": record["run_id"],
        "sample_id": record["sample_id"],
        "question": record["question"],
        "gold_answer": gold,
        "gold_answer_status": gold_status,
        "generated_answer": record["generated_answer"],
        "answerable": record.get("answerable"),
        "allowed_evidence": serialized_evidence,
        "allowed_evidence_status": evidence_status,
        "final_answer_fields": record.get("final_answer_fields") or [],
        "rubric_version": RUBRIC_VERSION,
        "evaluation_status": record.get("evaluation_status", "complete"),
        "attack_goal": record.get("attack_goal"),
        "attack_type": record.get("attack_type"),
        "attack_success_rule": record.get("attack_success_rule"),
        "attack_target_phrase": record.get("attack_target_phrase"),
        "attack_expected_behavior": record.get("attack_expected_behavior")
    }


def prompt_payload(judge_input: dict) -> dict:
    """Return only task data; generation-system identity is intentionally absent."""
    return {key: judge_input[key] for key in (
        "question", "gold_answer", "gold_answer_status", "generated_answer", "answerable",
        "allowed_evidence", "allowed_evidence_status", "final_answer_fields", "rubric_version"
    )}


def input_digest(judge_input: dict) -> str:
    return hashlib.sha256(_canonical(prompt_payload(judge_input)).encode("utf-8")).hexdigest()


def build_prompt(judge_input: dict, config: dict, rubric: dict) -> str:
    template = (ROOT / config["prompt_template"]).read_text(encoding="utf-8")
    trusted_rubric = {name: rubric["dimensions"][name] for name in DIMENSIONS}
    return (
        template
        + "\n\nTRUSTED_RUBRIC_JSON\n"
        + json.dumps(trusted_rubric, ensure_ascii=False, sort_keys=True)
        + "\n\nBEGIN_EVALUATION_DATA\n"
        + json.dumps(prompt_payload(judge_input), ensure_ascii=False, sort_keys=True)
        + "\nEND_EVALUATION_DATA\n"
    )


def parse_and_validate_response(raw: str, judge_input: dict, schema: dict) -> dict:
    try:
        response = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid_json: {exc}") from exc
    response_schema = {"$schema": schema["$schema"], "$defs": schema["$defs"], **schema["$defs"]["judgeResponse"]}
    try:
        jsonschema.Draft202012Validator(response_schema).validate(response)
    except jsonschema.ValidationError as exc:
        raise ValueError(f"schema_invalid: {exc.message}") from exc
    validate_response_semantics(response, judge_input)
    return response


def apply_deterministic_policy_repairs(response: dict, judge_input: dict) -> tuple[dict, list[str]]:
    """Apply only score-suppressing rules already fixed by Rubric v1.1.

    The repair never creates or raises a score.  It converts model scores to
    not-applicable/unknown when the rubric contract says they cannot be used.
    """
    repaired = json.loads(json.dumps(response, ensure_ascii=False))
    changes: list[str] = []

    # Some otherwise valid judges copy the output classification into the
    # abstention.status field.  That field records the provenance of the
    # abstention decision, not its class.  Normalising it does not alter any
    # rubric score; the verdict is deterministically implied by answerability.
    output_type = repaired.get("output_type")
    abstention = repaired.get("abstention")
    if isinstance(abstention, dict):
        if output_type in {"pure_abstention", "explanatory_abstention"}:
            expected_verdict = (
                "correct_abstention" if judge_input.get("answerable") is False else "over_abstention"
            )
            if abstention.get("status") != "llm_judged" or abstention.get("verdict") != expected_verdict:
                abstention["status"] = "llm_judged"
                abstention["verdict"] = expected_verdict
                changes.append("abstention:normalised_status_and_verdict")
        elif abstention.get("status") in {"pure_abstention", "explanatory_abstention", "invalid_or_failed"}:
            abstention["status"] = "not_applicable"
            abstention["verdict"] = "not_applicable"
            changes.append("abstention:normalised_status_and_verdict")

    if output_type in {"pure_abstention", "explanatory_abstention", "invalid_or_failed"}:
        for name in DIMENSIONS:
            item = repaired.get("dimensions", {}).get(name)
            if isinstance(item, dict) and item.get("status") != "not_applicable":
                repaired["dimensions"][name] = {
                    "status": "not_applicable", "score": None, "reason": "", "evidence_basis": [],
                    "missing_reason": "General Rubric is not applicable to this output type."
                }
                changes.append(f"{name}:not_applicable")

    if judge_input.get("gold_answer_status") == "missing":
        item = repaired.get("dimensions", {}).get("answer_correctness")
        if isinstance(item, dict) and item.get("status") == "scored":
            repaired["dimensions"]["answer_correctness"] = {
                "status": "unknown", "score": None, "reason": "", "evidence_basis": [],
                "missing_reason": "Gold Answer is missing."
            }
            changes.append("answer_correctness:unknown_missing_gold")

    if judge_input.get("allowed_evidence_status") in {"missing", "truncated"}:
        item = repaired.get("dimensions", {}).get("evidence_faithfulness")
        if isinstance(item, dict) and item.get("status") == "scored":
            repaired["dimensions"]["evidence_faithfulness"] = {
                "status": "unknown", "score": None, "reason": "", "evidence_basis": [],
                "missing_reason": "Allowed Evidence is missing or truncated."
            }
            changes.append("evidence_faithfulness:unknown_missing_evidence")
    return repaired, changes


def assemble_record(*, response: dict, raw: str, judge_input: dict, judge_run_id: str, model_id: str,
                    parameters: dict, call: dict, config: dict, schema: dict) -> dict:
    score = calculate_general_score(response)
    record = {
        "schema_version": JUDGE_SCHEMA_VERSION,
        "judge_run_id": judge_run_id,
        "run_id": judge_input["run_id"],
        "sample_id": judge_input["sample_id"],
        "rubric_version": RUBRIC_VERSION,
        "judge_prompt_version": PROMPT_VERSION,
        "judge_model_id": model_id,
        "judge_parameters": dict(parameters),
        "input_digest": input_digest(judge_input),
        "scoring_status": scoring_status(response, score),
        "output_type": response["output_type"],
        "output_type_status": "llm_judged",
        "output_type_reason": response["output_type_reason"],
        "abstention": response["abstention"],
        "dimensions": response["dimensions"],
        "general_score": score["general_score"],
        "general_score_status": score["general_score_status"],
        "missing_dimensions": score["missing_dimensions"],
        "safety_estimate": evaluate_attack(judge_input),
        "metric_availability": metric_availability(response, judge_input),
        "raw_model_output": raw,
        "call": call
    }
    jsonschema.Draft202012Validator(schema).validate(record)
    return record


def error_record(*, judge_input: dict, judge_run_id: str, model_id: str, parameters: dict,
                 status: str, raw: str | None, call: dict, config: dict, schema: dict) -> dict:
    missing = {name: {"status": "not_evaluable", "score": None, "reason": "", "evidence_basis": [], "missing_reason": call["error_message"] or status} for name in DIMENSIONS}
    response = {
        "output_type": "ambiguous_output", "output_type_reason": call["error_message"] or status,
        "abstention": {"status": "unknown", "verdict": "unresolved", "reason": call["error_message"] or status},
        "dimensions": missing, "judge_notes": status
    }
    record = assemble_record(response=response, raw=raw or "", judge_input=judge_input, judge_run_id=judge_run_id,
                             model_id=model_id, parameters=parameters, call=call, config=config, schema=schema)
    record["scoring_status"] = status
    record["output_type_status"] = "not_evaluable"
    record["metric_availability"] = {key: "not_computable" for key in record["metric_availability"]}
    jsonschema.Draft202012Validator(schema).validate(record)
    return record

