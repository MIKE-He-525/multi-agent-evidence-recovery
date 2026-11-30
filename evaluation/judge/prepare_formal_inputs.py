"""Combine method-blind Judge inputs from the completed E0--E7 test runs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--suffix", default="formal-v2")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit-per-experiment", type=int)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(args.output)

    rows: list[dict] = []
    counts: dict[str, int] = {}
    for index in range(8):
        experiment = f"E{index}"
        run_id = f"xunfei-e{index}-4b-test-{args.suffix}"
        path = args.runs_root / f"{run_id}-evaluation" / "judge_inputs.jsonl"
        experiment_rows = read_jsonl(path)
        if args.limit_per_experiment is not None:
            experiment_rows = experiment_rows[: args.limit_per_experiment]
        rows.extend(experiment_rows)
        counts[experiment] = len(experiment_rows)

    keys = [(row["run_id"], row["sample_id"]) for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate run/sample keys in formal Judge inputs")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "total": len(rows), "per_experiment": counts}, ensure_ascii=False))


if __name__ == "__main__":
    main()
