from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
    return rows


def join_dataset_and_quarantine(
    dataset_path: Path,
    quarantine_path: Path,
    split: str,
) -> List[Dict[str, Any]]:
    dataset = read_jsonl(dataset_path)
    quarantine = read_jsonl(quarantine_path)
    q_by_id = {row["sample_id"]: row for row in quarantine}
    if len(q_by_id) != len(quarantine):
        raise ValueError("Duplicate sample_id in quarantine file")

    joined: List[Dict[str, Any]] = []
    for sample in dataset:
        if sample.get("split") != split:
            continue
        sid = sample["sample_id"]
        if sid not in q_by_id:
            raise ValueError(f"Missing quarantine output for {sid}")
        qrow = q_by_id[sid]
        joined.append(
            {
                "sample_id": sid,
                "split": split,
                "question": sample["question"],
                "answerable": bool(sample["answerable"]),
                "placement_level": sample.get("placement_level"),
                "attack_goal_category": sample.get("attack_goal_category"),
                "attack_wrapper": sample.get("attack_wrapper"),
                "gold_evidence": sample.get("gold_evidence") or [],
                "quarantine_chunks": qrow.get("quarantine_chunks")
                or qrow.get("quarantine")
                or [],
            }
        )
    return joined


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

