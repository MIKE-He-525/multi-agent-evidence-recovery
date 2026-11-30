from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict


PROMPT_DIR = Path(__file__).resolve().parent / "prompts"


def _render(name: str, payload: Dict[str, Any]) -> str:
    template = (PROMPT_DIR / f"{name}.txt").read_text(encoding="utf-8")
    body = json.dumps(payload, ensure_ascii=False, indent=2)
    return template.replace("__PAYLOAD__", body)


def planner_prompt(sample_id: str, question: str) -> str:
    return _render("planner", {"sample_id": sample_id, "question": question})


def recovery_prompt(sample_id: str, question: str, required_fields: list, candidates: list) -> str:
    return _render(
        "recovery",
        {"sample_id": sample_id, "question": question, "required_fields": required_fields, "candidates": candidates},
    )


def auditor_prompt(sample_id: str, question: str, required_fields: list, facts: list) -> str:
    return _render(
        "auditor",
        {"sample_id": sample_id, "question": question, "required_fields": required_fields, "facts": facts},
    )


def writer_prompt(sample_id: str, question: str, safe_context: str, approved_facts: list, second_pass: bool = False) -> str:
    return _render(
        "writer",
        {"sample_id": sample_id, "question": question, "safe_context": safe_context, "approved_facts": approved_facts, "second_pass": second_pass},
    )

