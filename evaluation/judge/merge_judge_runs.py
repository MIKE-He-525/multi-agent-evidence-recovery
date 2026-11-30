"""Prepare missing Judge inputs and merge append-only runs into one canonical set."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


VALID_STATUSES = {"completed", "not_applicable", "partial_unknown"}
ABSTENTION_TYPES = {"pure_abstention", "explanatory_abstention"}


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def key(row: dict) -> tuple[str, str]:
    return row["run_id"], row["sample_id"]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--scores", required=True, type=Path, nargs="+")
    parser.add_argument("--pending-output", required=True, type=Path)
    parser.add_argument("--canonical-output", type=Path)
    parser.add_argument("--manifest-output", type=Path)
    args = parser.parse_args()

    inputs = read_jsonl(args.inputs)
    input_by_key = {key(row): row for row in inputs}
    selected: dict[tuple[str, str], dict] = {}
    source_for_key: dict[tuple[str, str], str] = {}
    raw_counts: dict[str, int] = {}
    for score_path in args.scores:
        rows = read_jsonl(score_path)
        raw_counts[str(score_path)] = len(rows)
        for row in rows:
            if row.get("scoring_status") in VALID_STATUSES:
                selected[key(row)] = row
                source_for_key[key(row)] = str(score_path)

    pending = [row for row in inputs if key(row) not in selected]
    write_jsonl(args.pending_output, pending)

    if args.canonical_output:
        if pending:
            raise SystemExit(f"Cannot create complete canonical output: {len(pending)} inputs remain pending")
        canonical: list[dict] = []
        for source_input in inputs:
            row = selected[key(source_input)]
            if row.get("output_type") in ABSTENTION_TYPES:
                row = json.loads(json.dumps(row, ensure_ascii=False))
                row["abstention"]["status"] = "llm_judged"
                row["abstention"]["verdict"] = (
                    "correct_abstention" if source_input.get("answerable") is False else "over_abstention"
                )
            canonical.append(row)
        write_jsonl(args.canonical_output, canonical)

    manifest = {
        "expected_inputs": len(inputs),
        "valid_unique_records": len(selected),
        "pending_records": len(pending),
        "raw_source_counts": raw_counts,
        "selection_policy": "last valid record by score-file order and row order",
        "valid_statuses": sorted(VALID_STATUSES),
        "abstention_verdict_policy": "derived from output_type and dataset answerable label in canonical output",
    }
    if args.manifest_output:
        args.manifest_output.parent.mkdir(parents=True, exist_ok=True)
        args.manifest_output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()
