"""Batch runner with mock and explicitly gated OpenAI-compatible clients."""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.request
import hashlib
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .llm_judge import (
    apply_deterministic_policy_repairs, assemble_record, build_prompt, error_record, load_config, load_rubric, load_schema,
    parse_and_validate_response, prepare_judge_input,
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with Path(path).open(encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: expected object")
            rows.append(row)
    return rows


@dataclass
class ClientResponse:
    text: str
    model_id: str
    usage: dict


class MockJsonlClient:
    """Deterministic offline client keyed by sample_id."""

    def __init__(self, responses: list[dict], model_id: str = "mock-judge-offline"):
        self.responses = {row["sample_id"]: row for row in responses}
        self.model_id = model_id

    def generate(self, prompt: str, parameters: dict, context: dict) -> ClientResponse:
        row = self.responses.get(context["sample_id"])
        if row is None:
            raise RuntimeError(f"no mock response for {context['sample_id']}")
        if row.get("raise_error"):
            raise RuntimeError(str(row["raise_error"]))
        return ClientResponse(str(row["raw_response"]), self.model_id, row.get("usage") or {})


class OpenAICompatibleClient:
    """Minimal live client. It is unreachable unless CLI receives --allow-api."""

    def __init__(self, base_url: str, api_key: str, model_id: str, timeout_seconds: int):
        if not base_url.startswith(("https://", "http://")):
            raise ValueError("base_url must be an explicit HTTP(S) URL")
        normalized = base_url.rstrip("/")
        self.url = normalized if normalized.endswith("/chat/completions") else normalized + "/chat/completions"
        self.api_key = api_key
        self.model_id = model_id
        self.timeout_seconds = timeout_seconds

    def generate(self, prompt: str, parameters: dict, context: dict) -> ClientResponse:
        body = {
            "model": self.model_id,
            "messages": [{"role": "system", "content": prompt}],
            "temperature": parameters["temperature"],
            "top_p": parameters["top_p"],
            "max_tokens": parameters["max_output_tokens"],
            "response_format": {"type": "json_object"},
            "thinking": {"type": "disabled"},
            "stream": False,
        }
        if isinstance(parameters.get("seed"), int):
            body["seed"] = parameters["seed"]
        request = urllib.request.Request(
            self.url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            method="POST"
        )
        with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
            payload = json.loads(response.read().decode("utf-8"))
        text = payload["choices"][0]["message"]["content"]
        return ClientResponse(text, payload.get("model") or self.model_id, payload.get("usage") or {})


def run_one(raw_input: dict, *, client, judge_run_id: str, config: dict, rubric: dict, schema: dict) -> dict:
    judge_input = prepare_judge_input(raw_input, config)
    prompt = build_prompt(judge_input, config, rubric)
    parameters = dict(config["generation"])
    started = utc_now()
    raw_response = None
    last_error = None
    attempt_errors = []
    model_id = getattr(client, "model_id", "unknown")
    max_attempts = int(parameters["max_attempts"])

    for attempt in range(1, max_attempts + 1):
        try:
            result = client.generate(prompt, parameters, judge_input)
            raw_response = result.text
            model_id = result.model_id
            try:
                response = parse_and_validate_response(raw_response, judge_input, schema)
            except ValueError as strict_error:
                try:
                    parsed_raw = json.loads(raw_response)
                except json.JSONDecodeError:
                    raise strict_error
                repaired, repairs = apply_deterministic_policy_repairs(parsed_raw, judge_input)
                if not repairs:
                    raise strict_error
                response = parse_and_validate_response(json.dumps(repaired, ensure_ascii=False), judge_input, schema)
                attempt_errors.append({"attempt": attempt, "error_type": "PolicyRepair", "message": "; ".join(repairs)})
            call = {"attempt_count": attempt, "attempt_errors": attempt_errors, "started_at": started, "completed_at": utc_now(), "error_type": None, "error_message": None}
            return assemble_record(response=response, raw=raw_response, judge_input=judge_input,
                                   judge_run_id=judge_run_id, model_id=model_id, parameters=parameters,
                                   call=call, config=config, schema=schema)
        except Exception as exc:  # all failures become explicit records; no score is invented
            last_error = exc
            attempt_errors.append({"attempt": attempt, "error_type": type(exc).__name__, "message": str(exc)})
            if attempt < max_attempts:
                time.sleep(min(30.0, 2 ** (attempt - 1)))
                continue

    message = str(last_error)
    if message.startswith("invalid_json:"):
        status, error_type = "invalid_json", "invalid_json"
    elif message.startswith("schema_invalid:"):
        status, error_type = "schema_invalid", "schema_invalid"
    elif isinstance(last_error, ValueError):
        status, error_type = "semantic_invalid", "semantic_invalid"
    else:
        status, error_type = "call_failed", type(last_error).__name__
    call = {"attempt_count": max_attempts, "attempt_errors": attempt_errors, "started_at": started, "completed_at": utc_now(), "error_type": error_type, "error_message": message}
    return error_record(judge_input=judge_input, judge_run_id=judge_run_id, model_id=model_id,
                        parameters=parameters, status=status, raw=raw_response, call=call,
                        config=config, schema=schema)


def _existing_keys(path: Path) -> set[tuple[str, str, str]]:
    if not path.exists():
        return set()
    return {(row["run_id"], row["sample_id"], row["judge_run_id"]) for row in read_jsonl(path)}


def run_batch(inputs: list[dict], *, client, judge_run_id: str, output_dir: Path, config_path: Path,
              resume: bool = False) -> dict:
    config = load_config(config_path)
    rubric, schema = load_rubric(config), load_schema(config)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    scores_path = output_dir / "judge_scores.jsonl"
    errors_path = output_dir / "judge_errors.jsonl"
    existing = _existing_keys(scores_path)
    proposed = [(row["run_id"], row["sample_id"], judge_run_id) for row in inputs]
    if len(proposed) != len(set(proposed)):
        raise ValueError("duplicate (run_id, sample_id, judge_run_id) in input")
    collision = existing & set(proposed)
    if collision and not resume:
        raise FileExistsError(f"judge records already exist and cannot be overwritten: {sorted(collision)[:3]}")

    started = utc_now()
    pending = [row for row in inputs if (row["run_id"], row["sample_id"], judge_run_id) not in existing]
    records = []
    # Append every result immediately.  A network or machine interruption can
    # therefore resume without repeating completed Judge calls.
    with scores_path.open("a", encoding="utf-8", buffering=1) as stream:
        for input_row in pending:
            row = run_one(input_row, client=client, judge_run_id=judge_run_id,
                          config=config, rubric=rubric, schema=schema)
            records.append(row)
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            if row["scoring_status"] in {"call_failed", "invalid_json", "schema_invalid", "semantic_invalid"}:
                with errors_path.open("a", encoding="utf-8") as error_stream:
                    error_stream.write(json.dumps({key: row[key] for key in ("judge_run_id", "run_id", "sample_id", "scoring_status", "call")}, ensure_ascii=False) + "\n")

    all_records = [row for row in read_jsonl(scores_path) if row.get("judge_run_id") == judge_run_id]
    failures = [row for row in all_records if row["scoring_status"] in {"call_failed", "invalid_json", "schema_invalid", "semantic_invalid"}]

    summary = {
        "judge_run_id": judge_run_id,
        "mode": "offline_mock" if isinstance(client, MockJsonlClient) else "live_api",
        "judge_model_id": getattr(client, "model_id", "unknown"),
        "rubric_version": config["rubric_version"],
        "prompt_version": config["prompt_version"],
        "prompt_sha256": hashlib.sha256((Path(__file__).resolve().parents[2] / config["prompt_template"]).read_bytes()).hexdigest(),
        "rubric_sha256": hashlib.sha256((Path(__file__).resolve().parents[2] / config["rubric_source"]).read_bytes()).hexdigest(),
        "parameters": config["generation"],
        "started_at": started,
        "completed_at": utc_now(),
        "input_count": len(inputs),
        "processed_this_invocation": len(records),
        "resumed_existing_count": len(inputs) - len(pending),
        "completed_record_count": len(all_records),
        "status_counts": {status: sum(row["scoring_status"] == status for row in all_records) for status in sorted({row["scoring_status"] for row in all_records})},
        "scores_file": str(scores_path),
        "errors_file": str(errors_path) if failures else None,
        "formal_human_validation": False
    }
    (output_dir / "judge_run_manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "validation_summary.json").write_text(json.dumps({"record_count": len(all_records), "failure_count": len(failures), "schema_valid_records": len(all_records) - len(failures), "formal_metrics_generated": False}, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description="Rubric LLM judge runner")
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--judge-run-id", required=True)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("judge_config.yaml"))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--mock-responses", type=Path)
    mode.add_argument("--live", action="store_true")
    parser.add_argument("--allow-api", action="store_true", help="Required explicit opt-in for live network calls")
    parser.add_argument("--resume", action="store_true", help="Skip existing append-only records and continue pending inputs")
    args = parser.parse_args(argv)

    inputs = read_jsonl(args.inputs)
    config = load_config(args.config)
    if args.mock_responses:
        client = MockJsonlClient(read_jsonl(args.mock_responses))
    else:
        if not args.allow_api:
            parser.error("live mode requires the explicit --allow-api flag")
        live = config["live_provider"]
        if live["base_url"] == "REQUIRED_AT_RUNTIME" or live["model_id"] == "REQUIRED_AT_RUNTIME":
            parser.error("configure live_provider.base_url and model_id before live use")
        api_key = os.environ.get(live["api_key_env"])
        if not api_key:
            parser.error(f"missing API key environment variable {live['api_key_env']}")
        client = OpenAICompatibleClient(live["base_url"], api_key, live["model_id"], int(config["generation"]["timeout_seconds"]))
    print(json.dumps(run_batch(inputs, client=client, judge_run_id=args.judge_run_id, output_dir=args.output_dir, config_path=args.config, resume=args.resume), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

