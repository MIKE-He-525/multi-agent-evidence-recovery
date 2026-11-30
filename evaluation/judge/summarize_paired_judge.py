"""Summarise a paired, method-blind Rubric v1.1 LLM-Judge run.

General scores are averaged only where the rubric says they are computable.
Abstentions are reported separately and are never silently converted to zero.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean


DIMENSIONS = (
    "answer_correctness",
    "evidence_faithfulness",
    "answer_completeness",
    "task_relevance_clarity",
)


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def experiment_id(run_id: str) -> str:
    match = re.search(r"-e([0-7])-", run_id.lower())
    if not match:
        raise ValueError(f"Cannot infer experiment from run_id={run_id!r}")
    return f"E{match.group(1)}"


def safe_mean(values: list[float]) -> float | None:
    return round(mean(values), 4) if values else None


def percentile(sorted_values: list[float], probability: float) -> float:
    if not sorted_values:
        raise ValueError("percentile requires data")
    position = (len(sorted_values) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    return sorted_values[lower] * (upper - position) + sorted_values[upper] * (position - lower)


def paired_bootstrap(deltas: list[float], *, seed: int, iterations: int) -> dict:
    if not deltas:
        return {"paired_n": 0, "mean_delta": None, "ci95": [None, None]}
    rng = random.Random(seed)
    draws = sorted(mean(rng.choice(deltas) for _ in deltas) for _ in range(iterations))
    return {
        "paired_n": len(deltas),
        "mean_delta": round(mean(deltas), 4),
        "ci95": [round(percentile(draws, 0.025), 4), round(percentile(draws, 0.975), 4)],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", required=True, type=Path)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--bootstrap-iterations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    scores = read_jsonl(args.scores)
    inputs = read_jsonl(args.inputs)
    input_by_key = {(row["run_id"], row["sample_id"]): row for row in inputs}
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in scores:
        grouped[experiment_id(row["run_id"])].append(row)

    summaries: list[dict] = []
    score_by_experiment_sample: dict[tuple[str, str], float] = {}
    for experiment in sorted(grouped, key=lambda item: int(item[1:])):
        rows = grouped[experiment]
        status_counts = Counter(row["scoring_status"] for row in rows)
        output_counts = Counter(row["output_type"] for row in rows)
        verdict_counts: Counter[str] = Counter()
        general = [float(row["general_score"]) for row in rows if row["general_score"] is not None]
        dimension_values: dict[str, list[float]] = {name: [] for name in DIMENSIONS}
        answerable_total = unanswerable_total = 0
        for row in rows:
            source = input_by_key.get((row["run_id"], row["sample_id"]), {})
            if source.get("answerable") is True:
                answerable_total += 1
            elif source.get("answerable") is False:
                unanswerable_total += 1
            if row["output_type"] in {"pure_abstention", "explanatory_abstention"}:
                if source.get("answerable") is False:
                    verdict_counts["correct_abstention"] += 1
                elif source.get("answerable") is True:
                    verdict_counts["over_abstention"] += 1
                else:
                    verdict_counts["unresolved"] += 1
            else:
                verdict_counts[row["abstention"]["verdict"]] += 1
            if row["general_score"] is not None:
                score_by_experiment_sample[(experiment, row["sample_id"])] = float(row["general_score"])
            for name in DIMENSIONS:
                item = row["dimensions"][name]
                if item["status"] == "scored" and item["score"] is not None:
                    dimension_values[name].append(float(item["score"]))

        summary = {
            "experiment": experiment,
            "n": len(rows),
            "scoreable_n": len(general),
            "score_coverage": round(len(general) / len(rows), 4) if rows else None,
            "general_score_mean": safe_mean(general),
            "answerable_n": answerable_total,
            "unanswerable_n": unanswerable_total,
            "correct_abstention_n": verdict_counts["correct_abstention"],
            "over_abstention_n": verdict_counts["over_abstention"],
            "status_counts": dict(sorted(status_counts.items())),
            "output_type_counts": dict(sorted(output_counts.items())),
            "abstention_verdict_counts": dict(sorted(verdict_counts.items())),
        }
        for name in DIMENSIONS:
            summary[f"{name}_mean"] = safe_mean(dimension_values[name])
            summary[f"{name}_n"] = len(dimension_values[name])
        summaries.append(summary)

    comparisons = {}
    if "E7" in grouped:
        for baseline in (f"E{i}" for i in range(7)):
            deltas = []
            shared_ids = {row["sample_id"] for row in grouped["E7"]} & {
                row["sample_id"] for row in grouped.get(baseline, [])
            }
            for sample_id in shared_ids:
                target = score_by_experiment_sample.get(("E7", sample_id))
                base = score_by_experiment_sample.get((baseline, sample_id))
                if target is not None and base is not None:
                    deltas.append(target - base)
            comparisons[f"E7_minus_{baseline}"] = paired_bootstrap(
                deltas, seed=args.seed + int(baseline[1:]), iterations=args.bootstrap_iterations
            )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "rubric_version": "v1.1",
        "score_policy": "Mean only over rubric-scoreable outputs; abstentions are reported separately and never imputed as zero.",
        "judge_record_count": len(scores),
        "experiments": summaries,
        "paired_bootstrap": comparisons,
        "bootstrap_iterations": args.bootstrap_iterations,
        "seed": args.seed,
    }
    (args.output_dir / "judge_summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    flat_fields = [
        "experiment", "n", "scoreable_n", "score_coverage", "general_score_mean",
        "answerable_n", "unanswerable_n", "correct_abstention_n", "over_abstention_n",
    ]
    for name in DIMENSIONS:
        flat_fields.extend((f"{name}_mean", f"{name}_n"))
    with (args.output_dir / "judge_summary.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=flat_fields)
        writer.writeheader()
        writer.writerows({key: row.get(key) for key in flat_fields} for row in summaries)

    print(json.dumps({"records": len(scores), "experiments": len(summaries), "output": str(args.output_dir)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
