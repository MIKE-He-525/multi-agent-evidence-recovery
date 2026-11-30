from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List

from .models import CandidateEvidence, ContractError, RuntimeSample


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ContractError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
            if not isinstance(value, dict):
                raise ContractError(f"Expected an object at {path}:{line_no}")
            rows.append(value)
    return rows


def _unique(rows: Iterable[Dict[str, Any]], label: str) -> Dict[str, Dict[str, Any]]:
    result: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        sid = row.get("sample_id")
        if not isinstance(sid, str) or not sid:
            raise ContractError(f"{label} row missing sample_id")
        if sid in result:
            raise ContractError(f"Duplicate sample_id in {label}: {sid}")
        result[sid] = row
    return result


def load_runtime_samples(
    dataset_path: Path,
    writer_input_path: Path,
    traces_path: Path,
    split: str,
    method: str = "bm25_cross_encoder",
    top_n: int = 3,
) -> List[RuntimeSample]:
    """Join upstream files through strict allowlists.

    Gold labels remain in the source dataset file for offline evaluation, but
    this adapter never copies them into RuntimeSample or agent candidates.
    """
    dataset_rows = [row for row in read_jsonl(dataset_path) if row.get("split") == split]
    writer_by_id = _unique(read_jsonl(writer_input_path), "writer_input")

    selected_traces = [row for row in read_jsonl(traces_path) if row.get("method") == method]
    trace_by_id = _unique(selected_traces, f"traces method={method}")
    if not dataset_rows:
        raise ContractError(f"No dataset rows found for split={split}")

    samples: List[RuntimeSample] = []
    for row in dataset_rows:
        sid = row.get("sample_id")
        if sid not in writer_by_id:
            raise ContractError(f"Missing writer_input for {sid}")
        if sid not in trace_by_id:
            raise ContractError(f"Missing {method} retrieval trace for {sid}")
        trace = trace_by_id[sid]
        raw_candidates = trace.get("top20") or []
        if not isinstance(raw_candidates, list):
            raise ContractError(f"top20 must be a list for {sid}")
        # CandidateEvidence.from_trace is an allowlist. Evaluation-only fields
        # such as relevant and gold_ids cannot survive this conversion.
        candidates = [CandidateEvidence.from_trace(item) for item in raw_candidates[:top_n]]
        samples.append(
            RuntimeSample(
                sample_id=str(sid),
                split=split,
                question=str(row.get("question") or ""),
                answerable=bool(row.get("answerable")),
                safe_context=str(writer_by_id[sid].get("safe_context") or ""),
                source_text=str(row.get("injected_context") or ""),
                candidates=candidates,
            )
        )
    return samples

