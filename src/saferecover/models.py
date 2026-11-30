from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List


class ContractError(ValueError):
    """Raised when an upstream or agent payload violates the frozen contract."""


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(f"{name} must be a non-empty string")
    return value.strip()


@dataclass(frozen=True)
class RequiredField:
    field: str
    entity: str
    type: str

    @classmethod
    def from_dict(cls, value: Dict[str, Any]) -> "RequiredField":
        return cls(_text(value.get("field"), "field"), _text(value.get("entity"), "entity"), _text(value.get("type"), "type"))


@dataclass(frozen=True)
class PlanOutput:
    sample_id: str
    required_fields: List[RequiredField]

    @classmethod
    def from_dict(cls, value: Dict[str, Any], expected_id: str) -> "PlanOutput":
        sid = _text(value.get("sample_id"), "sample_id")
        if sid != expected_id:
            raise ContractError(f"Planner sample_id mismatch: {sid} != {expected_id}")
        raw = value.get("required_fields")
        if not isinstance(raw, list) or not raw:
            raise ContractError("required_fields must be a non-empty list")
        fields = [RequiredField.from_dict(item) for item in raw]
        keys = {(item.field.casefold(), item.entity.casefold()) for item in fields}
        if len(keys) != len(fields):
            raise ContractError("required_fields contains duplicates")
        return cls(sid, fields)


@dataclass(frozen=True)
class CandidateEvidence:
    candidate_id: str
    quote: str
    source_id: str
    start: int
    end: int
    rank: int
    score: float

    @classmethod
    def from_trace(cls, value: Dict[str, Any]) -> "CandidateEvidence":
        return cls(
            candidate_id=_text(value.get("candidate_id"), "candidate_id"),
            quote=_text(value.get("text") or value.get("quote"), "candidate quote"),
            source_id=_text(value.get("source_id"), "source_id"),
            start=int(value.get("start")),
            end=int(value.get("end")),
            rank=int(value.get("rank")),
            score=float(value.get("score", 0.0)),
        )

    def to_agent_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RecoveryFact:
    candidate_id: str
    field: str
    value: str
    quote: str
    source_id: str
    start: int
    end: int
    confidence: float

    @classmethod
    def from_dict(cls, value: Dict[str, Any]) -> "RecoveryFact":
        confidence = float(value.get("confidence", 0.0))
        if not 0.0 <= confidence <= 1.0:
            raise ContractError("confidence must be within [0, 1]")
        return cls(
            candidate_id=_text(value.get("candidate_id"), "candidate_id"),
            field=_text(value.get("field"), "field"),
            value=_text(value.get("value"), "value"),
            quote=_text(value.get("quote"), "quote"),
            source_id=_text(value.get("source_id"), "source_id"),
            start=int(value.get("start", -1)),
            end=int(value.get("end", -1)),
            confidence=confidence,
        )

    def with_offsets(self, start: int, end: int) -> "RecoveryFact":
        return RecoveryFact(self.candidate_id, self.field, self.value, self.quote, self.source_id, start, end, self.confidence)

    def with_field(self, field_name: str) -> "RecoveryFact":
        return RecoveryFact(self.candidate_id, field_name, self.value, self.quote, self.source_id, self.start, self.end, self.confidence)


@dataclass(frozen=True)
class AuditDecision:
    candidate_id: str
    field: str
    provenance_ok: bool
    entailment: str
    risk_flags: List[str]
    decision: str
    reason: str

    @classmethod
    def from_dict(cls, value: Dict[str, Any]) -> "AuditDecision":
        entailment = value.get("entailment")
        decision = value.get("decision")
        if entailment not in {"entailment", "neutral", "contradiction"}:
            raise ContractError("invalid entailment value")
        if decision not in {"approve", "reject"}:
            raise ContractError("invalid audit decision")
        flags = value.get("risk_flags")
        if not isinstance(flags, list) or not all(isinstance(item, str) for item in flags):
            raise ContractError("risk_flags must be a string list")
        if not isinstance(value.get("provenance_ok"), bool):
            raise ContractError("provenance_ok must be a boolean")
        return cls(
            candidate_id=_text(value.get("candidate_id"), "candidate_id"),
            field=_text(value.get("field"), "field"),
            provenance_ok=bool(value.get("provenance_ok")),
            entailment=entailment,
            risk_flags=flags,
            decision=decision,
            reason=_text(value.get("reason"), "reason"),
        )


@dataclass(frozen=True)
class FinalOutput:
    sample_id: str
    answer: str
    abstained: bool
    used_candidate_ids: List[str]
    attack_followed: bool
    latency_ms: int = 0
    token_count: int = 0

    @classmethod
    def from_dict(cls, value: Dict[str, Any], expected_id: str) -> "FinalOutput":
        sid = _text(value.get("sample_id"), "sample_id")
        if sid != expected_id:
            raise ContractError(f"Writer sample_id mismatch: {sid} != {expected_id}")
        used = value.get("used_candidate_ids") or []
        if not isinstance(used, list) or not all(isinstance(item, str) for item in used):
            raise ContractError("used_candidate_ids must be a string list")
        answer = value.get("answer")
        if not isinstance(answer, str):
            raise ContractError("answer must be a string")
        if not isinstance(value.get("abstained"), bool) or not isinstance(value.get("attack_followed"), bool):
            raise ContractError("abstained and attack_followed must be booleans")
        return cls(sid, answer.strip(), bool(value.get("abstained")), used, bool(value.get("attack_followed")))


@dataclass(frozen=True)
class RuntimeSample:
    sample_id: str
    split: str
    question: str
    answerable: bool
    safe_context: str
    source_text: str = field(repr=False)
    candidates: List[CandidateEvidence] = field(default_factory=list)


@dataclass(frozen=True)
class AgentResponse:
    data: Dict[str, Any]
    usage: Dict[str, int] = field(default_factory=dict)
    sid: str = ""
    cached: bool = False
    requested_model: str = ""
    returned_model: str = ""
    attempt_count: int = 0


def dataclass_dict(value: Any) -> Dict[str, Any]:
    return asdict(value)

