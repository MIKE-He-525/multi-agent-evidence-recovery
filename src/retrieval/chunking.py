from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Tuple


TITLE_RE = re.compile(r"^\s*\[[^\]\r\n]+\]\s*$")


def _line_spans(text: str) -> Iterable[Tuple[int, int, str]]:
    for match in re.finditer(r"[^\n]+(?:\n|$)", text):
        raw = match.group(0)
        if raw.strip():
            yield match.start(), match.end(), raw.strip()


def _sentence_windows(text: str, max_chars: int = 700) -> List[Tuple[int, int, str]]:
    spans = [m for m in re.finditer(r".+?(?:[.!?](?=\s|$)|$)", text, re.S) if m.group(0).strip()]
    if not spans:
        return [(0, len(text), text.strip())] if text.strip() else []
    out: List[Tuple[int, int, str]] = []
    for i, match in enumerate(spans):
        start = match.start()
        end = match.end()
        if i + 1 < len(spans) and spans[i + 1].end() - start <= max_chars:
            end = spans[i + 1].end()
        piece = text[start:end].strip()
        if piece:
            out.append((start, end, piece))
    return out


def build_candidates(sample_id: str, quarantine_chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Convert quarantine chunks into retrieval-sized passages.

    Strict-line chunks usually remain one candidate. Strict-block chunks are
    split by original lines so that a whole removed document block does not
    become a trivial single relevant candidate. Very long single lines are
    split into overlapping sentence windows.
    """
    candidates: List[Dict[str, Any]] = []
    seen = set()
    for parent_idx, chunk in enumerate(quarantine_chunks):
        text = chunk.get("text") or ""
        base_start = int(chunk.get("start", 0))
        lines = list(_line_spans(text))
        units: List[Tuple[int, int, str]] = []
        for li, (start, end, line) in enumerate(lines):
            if TITLE_RE.match(line) and li + 1 < len(lines):
                nstart, nend, nline = lines[li + 1]
                units.append((start, nend, f"{line}\n{nline}"))
                continue
            if len(line) > 700:
                for s, e, value in _sentence_windows(line):
                    units.append((start + s, start + e, value))
            else:
                units.append((start, end, line))
        if not units and text.strip():
            units = [(0, len(text), text.strip())]

        for unit_idx, (local_start, local_end, value) in enumerate(units):
            normalized = re.sub(r"\s+", " ", value).strip()
            if len(normalized) < 3 or normalized in seen:
                continue
            seen.add(normalized)
            candidates.append(
                {
                    "candidate_id": f"{sample_id}:c{len(candidates):04d}",
                    "sample_id": sample_id,
                    "parent_chunk_id": chunk.get("chunk_id") or f"{sample_id}:q{parent_idx:04d}",
                    "source_id": chunk.get("source_id"),
                    "text": value,
                    "start": base_start + local_start,
                    "end": base_start + local_end,
                    "risk_reason": chunk.get("risk_reason") or [],
                    "trust": "untrusted",
                }
            )
    return candidates

