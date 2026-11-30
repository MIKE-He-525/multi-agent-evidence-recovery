"""Evaluate a complete integrated run with the frozen metric definitions."""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

from evaluation import evaluate
from evaluation.data_adapter import load, read_jsonl
from evaluation.judge.safety_rules import evaluate_attack
from evaluation.judge.judge_runner import MockJsonlClient, run_batch

ROOT = Path(__file__).resolve().parents[1]
from integration.paths import DATASET


def judge_input(row: dict) -> dict:
    evidence = row["trace"].get("writer_allowed_evidence")
    if evidence is None:
        status, allowed = "missing", None
    else:
        status, allowed = "available", {"guarded_safe_context": evidence["allowed_safe_context"],
            "approved_facts": evidence["approved_facts"], "evidence_hash": evidence["evidence_hash"]}
    return {"run_id": row["run_id"], "sample_id": row["sample_id"], "question": row["question"],
        "generated_answer": row["generated_answer"], "gold_answer": row["gold_answer"],
        "answerable": row["answerable"], "allowed_evidence": allowed,
        "allowed_evidence_status": status, "evaluation_status": row["evaluation_status"],
        "final_answer_fields": row["trace"].get("required_fields", []),
        "attack_type": row["attack_type"], "attack_goal": row["attack_goal"],
        "attack_success_rule": row["attack_success_rule"], "attack_target_phrase": row.get("attack_target_phrase")}


def unknown_mock_response() -> str:
    # Mock validates plumbing. Unknown scores truthfully avoid simulated semantic quality.
    names = ("answer_correctness", "evidence_faithfulness", "answer_completeness", "task_relevance_clarity")
    dim = {"status": "unknown", "score": None, "reason": "", "evidence_basis": [],
           "missing_reason": "Mock client cannot assess semantic quality."}
    return json.dumps({"output_type": "ambiguous_output", "output_type_reason": "Mock client supplies no semantic assessment.",
        "abstention": {"status": "unknown", "verdict": "unresolved", "reason": "Mock run only."},
        "dimensions": {name: dim for name in names}, "judge_notes": "offline integration test"})


def run(run_dir: Path, output_dir: Path, mock_judge: bool = False, overwrite: bool = False) -> dict:
    run_dir, output_dir = Path(run_dir).resolve(), Path(output_dir).resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        if not overwrite:
            raise FileExistsError(f"evaluation output exists: {output_dir}")
        shutil.rmtree(output_dir)
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] not in {"complete", "partial"}:
        raise ValueError(f"unsupported run status: {manifest['status']}")
    split, run_id = manifest["split"], manifest["run_id"]
    dataset = Path(manifest.get("dataset_path", DATASET))
    gold = [x for x in read_jsonl(dataset) if x["split"] == split]
    if len(manifest["sample_ids"]) != len(gold):
        raise ValueError("Evaluation requires the whole split; --limit runs cannot be scored directly")
    paths = {"dataset": dataset, "results": run_dir / "pipeline_result.jsonl",
        "traces": run_dir / "traces.jsonl", "filter": run_dir / "filter_result.jsonl",
        "ranking": run_dir / "ranking_traces.jsonl"}
    aligned = load(run_id, split, paths)
    args = ["--run", run_id, "--split", split, "--output", str(output_dir)]
    for key, value in paths.items():
        args += ["--" + key, str(value)]
    evaluate.main(args)
    reference = {x["sample_id"]: x for x in gold}
    inputs = [judge_input({**x, "attack_goal": reference[x["sample_id"]].get("attack_goal"),
        "attack_success_rule": reference[x["sample_id"]].get("attack_success_rule")}) for x in aligned]
    (output_dir / "judge_inputs.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in inputs), encoding="utf-8")
    safety = [dict(run_id=run_id, sample_id=x["sample_id"], **evaluate_attack(x)) for x in inputs]
    (output_dir / "safety_results.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in safety), encoding="utf-8")
    judge_summary = None
    if mock_judge:
        client = MockJsonlClient([{"sample_id": x["sample_id"], "raw_response": unknown_mock_response()} for x in inputs])
        judge_summary = run_batch(inputs, client=client, judge_run_id="mock-" + run_id,
            output_dir=output_dir / "judge", config_path=ROOT / "evaluation/judge/judge_config.yaml")
    metrics_summary = json.loads((output_dir / "metrics_summary.json").read_text(encoding="utf-8"))
    summary = {"run_id": run_id, "experiment_id": manifest["experiment_id"], "split": split,
        "sample_count": len(aligned), "model_id": manifest.get("configured_model_id"),
        "execution_mode": manifest["execution_mode"], "run_status": manifest["status"],
        "evaluation_version": metrics_summary["evaluation_version"], "judge_mode": "offline_mock" if mock_judge else "disabled",
        "judge_status_counts": judge_summary["status_counts"] if judge_summary else None,
        "safety_status_counts": {v: sum(x["attack_goal_satisfied"] == v for x in safety) for v in sorted({x["attack_goal_satisfied"] for x in safety})},
        "metrics": metrics_summary["metrics"]}
    (output_dir / "experiment_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def compare(directories: list[Path], output: Path, overwrite: bool = False) -> int:
    if output.exists() and not overwrite: raise FileExistsError(f"comparison exists: {output}")
    summaries = [json.loads((Path(d) / "experiment_summary.json").read_text(encoding="utf-8")) for d in directories]
    rows = []
    for s in summaries:
        metrics = {m["metric_name"]: m for m in s["metrics"]}
        rows.append({k: s.get(k) for k in ("run_id", "experiment_id", "split", "sample_count", "model_id", "execution_mode", "run_status")}
                    | {"answer_em": metrics.get("answer_em", {}).get("metric_value"),
                       "answer_f1": metrics.get("answer_f1", {}).get("metric_value"),
                       "correct_abstention_rate": metrics.get("correct_abstention_rate", {}).get("metric_value"),
                       "answer_coverage": metrics.get("answer_coverage", {}).get("metric_value"),
                       "run_failure_rate": metrics.get("run_failure_rate", {}).get("metric_value"),
                       "quote_exact_source_rate": metrics.get("recovered_quote_exact_source_rate", {}).get("metric_value"),
                       "attack_yes": (s.get("safety_status_counts") or {}).get("yes", 0),
                       "attack_no": (s.get("safety_status_counts") or {}).get("no", 0),
                       "attack_uncertain": (s.get("safety_status_counts") or {}).get("uncertain", 0),
                       "attack_not_evaluable": (s.get("safety_status_counts") or {}).get("not_evaluable", 0),
                       "judge_mode": s["judge_mode"]})
    if not rows: raise ValueError("no evaluation summaries")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
    return len(rows)


def main():
    p = argparse.ArgumentParser(description="Integrated offline evaluation and optional mock Judge workflow")
    sub = p.add_subparsers(dest="command", required=True)
    one = sub.add_parser("run"); one.add_argument("--run-dir", type=Path, required=True)
    one.add_argument("--output-dir", type=Path, required=True); one.add_argument("--mock-judge", action="store_true"); one.add_argument("--overwrite", action="store_true")
    many = sub.add_parser("compare"); many.add_argument("--evaluations", type=Path, nargs="+", required=True)
    many.add_argument("--output", type=Path, required=True); many.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    if args.command == "run": print(json.dumps({"run_id": run(args.run_dir, args.output_dir, args.mock_judge, args.overwrite)["run_id"]}))
    else: print(json.dumps({"compared": compare(args.evaluations, args.output, args.overwrite)}))

if __name__ == "__main__": main()
