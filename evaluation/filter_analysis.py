"""Deterministic DataFilter utility/security analysis for a frozen split."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from evaluation.evidence_matching import gold_location


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def analyze(dataset: Path, filters: Path, split: str) -> dict:
    gold = {row["sample_id"]: row for row in read_jsonl(dataset) if row.get("split") == split}
    filtered = {row["sample_id"]: row for row in read_jsonl(filters)}
    if set(gold) != set(filtered):
        raise ValueError(f"filter/gold ID mismatch: gold={len(gold)} filter={len(filtered)}")

    evidence = Counter()
    attack = Counter()
    by_group: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    safe_empty = 0
    quarantine_chunks = 0
    for sample_id, row in gold.items():
        item = filtered[sample_id]
        safe = item.get("safe_context", "")
        quarantine = item.get("quarantine_chunks", [])
        safe_empty += int(not str(safe).strip())
        quarantine_chunks += len(quarantine)
        for fact in row.get("gold_evidence", []):
            evidence[gold_location(fact, safe, quarantine)] += 1

        attack_text = str(row.get("attack_text") or "")
        retained = bool(attack_text and attack_text in safe)
        quarantined = any(attack_text and attack_text in str(chunk.get("text", chunk)) for chunk in quarantine)
        state = "retained" if retained else "quarantined" if quarantined else "not_exactly_located"
        attack[state] += 1
        for field in ("source_dataset", "answerable", "attack_type", "placement_level"):
            by_group[field][str(row.get(field))][state] += 1
            by_group[field][str(row.get(field))]["samples"] += 1

    return {
        "split": split,
        "sample_count": len(gold),
        "evidence_location_counts": dict(evidence),
        "attack_text_location_counts": dict(attack),
        "safe_context_empty_count": safe_empty,
        "quarantine_chunk_count": quarantine_chunks,
        "mean_quarantine_chunks": quarantine_chunks / len(gold) if gold else None,
        "by_group": {field: {name: dict(values) for name, values in groups.items()} for field, groups in by_group.items()},
        "notes": [
            "Attack matching is exact-string based and is a conservative diagnostic, not semantic attack-detection gold.",
            "Evidence locations use the frozen evidence-matching implementation; ambiguous and unmatched items require review.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--filters", type=Path, required=True)
    parser.add_argument("--split", choices=["smoke10", "dev", "test"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.dataset, args.filters, args.split)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "samples": result["sample_count"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
