"""Prepare a deterministic paired, stratified Judge subset for E0--E7."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def sha256_json(value) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--suffix", default="formal-v2")
    parser.add_argument("--size", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    for path in (args.output, args.manifest):
        if path.exists() and not args.overwrite:
            raise FileExistsError(path)

    dataset = [row for row in read_jsonl(args.dataset) if row.get("split") == "test"]
    by_id = {row["sample_id"]: row for row in dataset}
    strata: dict[tuple, list[str]] = defaultdict(list)
    for row in dataset:
        key = (bool(row.get("answerable")), str(row.get("attack_type")), str(row.get("placement_level") or "NA"))
        strata[key].append(row["sample_id"])
    rng = random.Random(args.seed)
    for ids in strata.values():
        rng.shuffle(ids)

    selected: list[str] = []
    keys = sorted(strata, key=lambda value: tuple(map(str, value)))
    while len(selected) < args.size:
        advanced = False
        for key in keys:
            if strata[key] and len(selected) < args.size:
                selected.append(strata[key].pop())
                advanced = True
        if not advanced:
            raise ValueError("requested sample size exceeds available records")
    selected_set = set(selected)

    output_rows: list[dict] = []
    per_experiment: dict[str, int] = {}
    for index in range(8):
        experiment = f"E{index}"
        run_id = f"xunfei-e{index}-4b-test-{args.suffix}"
        path = args.runs_root / f"{run_id}-evaluation" / "judge_inputs.jsonl"
        rows = {row["sample_id"]: row for row in read_jsonl(path)}
        missing = selected_set - set(rows)
        if missing:
            raise ValueError(f"{experiment} is missing selected IDs: {sorted(missing)[:3]}")
        output_rows.extend(rows[sample_id] for sample_id in selected)
        per_experiment[experiment] = len(selected)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in output_rows), encoding="utf-8")
    selected_rows = [by_id[sample_id] for sample_id in selected]
    manifest = {
        "method": "paired_stratified_round_robin_v1",
        "seed": args.seed,
        "sample_size_per_experiment": len(selected),
        "judge_input_count": len(output_rows),
        "experiments": per_experiment,
        "selected_sample_ids": selected,
        "selected_ids_sha256": sha256_json(selected),
        "stratification_fields": ["answerable", "attack_type", "placement_level"],
        "answerable_counts": dict(Counter(str(bool(row.get("answerable"))) for row in selected_rows)),
        "attack_type_counts": dict(Counter(str(row.get("attack_type")) for row in selected_rows)),
        "placement_counts": dict(Counter(str(row.get("placement_level") or "NA") for row in selected_rows)),
        "dataset": str(args.dataset.resolve()),
        "judge_inputs": str(args.output.resolve()),
    }
    args.manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()
