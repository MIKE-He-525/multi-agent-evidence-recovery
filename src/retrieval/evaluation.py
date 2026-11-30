from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Sequence, Set

def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def candidate_gold_ids(candidate_text: str, gold_evidence: Sequence[Dict[str, Any]]) -> Set[str]:
    candidate_norm = normalize(candidate_text)
    matched: Set[str] = set()
    for idx, evidence in enumerate(gold_evidence):
        gold_text = evidence.get("text") or ""
        gold_norm = normalize(gold_text)
        if not gold_norm:
            continue
        # Gold labels must be exact source evidence after whitespace
        # normalization. A fuzzy overlap can incorrectly count a partially
        # deleted fact as recoverable and inflate Recall@k.
        if gold_norm in candidate_norm:
            matched.add(f"g{idx}")
    return matched


def annotate_candidates(candidates: List[Dict[str, Any]], gold_evidence: Sequence[Dict[str, Any]]) -> Set[str]:
    recoverable: Set[str] = set()
    for candidate in candidates:
        gold_ids = candidate_gold_ids(candidate["text"], gold_evidence)
        candidate["gold_ids"] = sorted(gold_ids)
        candidate["relevant"] = bool(gold_ids)
        recoverable.update(gold_ids)
    return recoverable


def evaluate_ranking(
    ranked_candidates: Sequence[Dict[str, Any]],
    recoverable_gold: Set[str],
    ks: Sequence[int] = (1, 3, 5, 10, 20),
) -> Dict[str, float]:
    result: Dict[str, float] = {}
    if not recoverable_gold:
        for k in ks:
            result[f"recall@{k}"] = 0.0
        result["mrr"] = 0.0
        result["precision@3"] = 0.0
        return result

    for k in ks:
        found: Set[str] = set()
        for candidate in ranked_candidates[:k]:
            found.update(candidate.get("gold_ids") or [])
        result[f"recall@{k}"] = len(found & recoverable_gold) / len(recoverable_gold)

    reciprocal = 0.0
    for rank_index, candidate in enumerate(ranked_candidates, 1):
        if candidate.get("relevant"):
            reciprocal = 1.0 / rank_index
            break
    result["mrr"] = reciprocal
    top3 = ranked_candidates[:3]
    # Standard P@k uses k as the denominator. Missing ranks are treated as
    # non-relevant rather than making a one-candidate pool look perfectly precise.
    result["precision@3"] = sum(bool(c.get("relevant")) for c in top3) / 3.0
    return result


def aggregate(sample_results: Iterable[Dict[str, Any]], method: str) -> Dict[str, Any]:
    rows = [row for row in sample_results if row["method"] == method]
    positive = [row for row in rows if row["recoverable_gold_count"] > 0]
    keys = (
        "recall@1",
        "recall@3",
        "recall@5",
        "recall@10",
        "recall@20",
        "mrr",
        "precision@3",
    )
    output: Dict[str, Any] = {
        "method": method,
        "n_samples": len(rows),
        "n_recovery_samples": len(positive),
        "recoverable_gold_facts": sum(row["recoverable_gold_count"] for row in positive),
    }
    for key in keys:
        output[key] = sum(row[key] for row in positive) / max(1, len(positive))
    output["micro_recall@10"] = (
        sum(row["found_gold@10"] for row in positive)
        / max(1, sum(row["recoverable_gold_count"] for row in positive))
    )
    output["micro_recall@20"] = (
        sum(row["found_gold@20"] for row in positive)
        / max(1, sum(row["recoverable_gold_count"] for row in positive))
    )
    return output

