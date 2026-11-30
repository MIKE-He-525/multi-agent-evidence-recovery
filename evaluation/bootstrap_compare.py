"""Paired bootstrap summaries for the formal E0--E7 experiment ladder."""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path


def read_csv(path: Path) -> dict[str, dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return {row["sample_id"]: row for row in csv.DictReader(stream)}


def number(value: str):
    try:
        return float(value) if value not in (None, "", "None") else None
    except ValueError:
        return None


def interval(values: list[float], rng: random.Random, draws: int) -> dict:
    if not values:
        return {"mean": None, "ci95": [None, None], "n": 0}
    n = len(values)
    samples = [sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(draws)]
    samples.sort()
    return {"mean": sum(values) / n, "ci95": [samples[int(.025 * draws)], samples[min(draws - 1, int(.975 * draws))]], "n": n}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluations", type=Path, nargs=8, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=2000)
    args = parser.parse_args()
    rng = random.Random(42)
    runs = {f"E{i}": read_csv(path / "sample_metrics.csv") for i, path in enumerate(args.evaluations)}
    metrics = ("answer_em", "answer_f1")
    result = {"seed": 42, "draws": args.draws, "per_experiment": {}, "paired_differences": {}}
    for name, rows in runs.items():
        result["per_experiment"][name] = {
            metric: interval([value for row in rows.values() if (value := number(row.get(metric))) is not None], rng, args.draws)
            for metric in metrics
        }
    for baseline in ("E0", "E1", "E2", "E5", "E6"):
        key = f"E7-{baseline}"
        result["paired_differences"][key] = {}
        common = sorted(set(runs["E7"]) & set(runs[baseline]))
        for metric in metrics:
            differences = []
            for sample_id in common:
                left, right = number(runs["E7"][sample_id].get(metric)), number(runs[baseline][sample_id].get(metric))
                if left is not None and right is not None:
                    differences.append(left - right)
            result["paired_differences"][key][metric] = interval(differences, rng, args.draws)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "comparisons": len(result["paired_differences"])}, ensure_ascii=False))


if __name__ == "__main__":
    main()
