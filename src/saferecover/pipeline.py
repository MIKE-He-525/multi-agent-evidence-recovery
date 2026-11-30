from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict
from typing import Any, Dict, List, Protocol

from .models import (
    AgentResponse,
    AuditDecision,
    ContractError,
    FinalOutput,
    PlanOutput,
    RecoveryFact,
    RuntimeSample,
)
from .prompts import auditor_prompt, planner_prompt, recovery_prompt, writer_prompt
from .security import canonicalize_field, guard_safe_context, locate_quote, normalized_value_in_quote, risk_flags


class AgentClient(Protocol):
    def call_json(self, agent: str, prompt: str, max_tokens: int) -> AgentResponse: ...


class SafeRecoverPipeline:
    MAX_TOKENS = {"planner": 512, "recovery": 1024, "auditor": 768, "writer": 512}

    def __init__(self, client: AgentClient, retry_writer_on_approved_facts: bool = True) -> None:
        self.client = client
        self.retry_writer_on_approved_facts = retry_writer_on_approved_facts

    def run(self, sample: RuntimeSample) -> Dict[str, Any]:
        started = time.perf_counter()
        agent_meta: List[Dict[str, Any]] = []

        plan_response = self.client.call_json("planner", planner_prompt(sample.sample_id, sample.question), self.MAX_TOKENS["planner"])
        agent_meta.append(self._meta("planner", plan_response))
        plan = PlanOutput.from_dict(plan_response.data, sample.sample_id)
        required = [asdict(item) for item in plan.required_fields]

        recovered: List[RecoveryFact] = []
        local_rejections: List[Dict[str, Any]] = []
        approved_facts: List[RecoveryFact] = []
        audit_decisions: List[AuditDecision] = []

        if sample.candidates:
            recovery_payload = [item.to_agent_dict() for item in sample.candidates]
            recovery_response = self.client.call_json(
                "recovery",
                recovery_prompt(sample.sample_id, sample.question, required, recovery_payload),
                self.MAX_TOKENS["recovery"],
            )
            agent_meta.append(self._meta("recovery", recovery_response))
            if recovery_response.data.get("sample_id") != sample.sample_id:
                raise ContractError("Recovery sample_id mismatch")
            facts_raw = recovery_response.data.get("facts") or []
            if not isinstance(facts_raw, list):
                raise ContractError("Recovery facts must be a list")
            candidate_by_id = {item.candidate_id: item for item in sample.candidates}
            allowed_fields = [item.field for item in plan.required_fields]
            seen_fact_keys = set()
            for raw in facts_raw:
                try:
                    fact = RecoveryFact.from_dict(raw)
                except (ContractError, TypeError, ValueError) as exc:
                    local_rejections.append(
                        {"candidate_id": str(raw.get("candidate_id", "unknown")), "reason": f"invalid_fact_contract:{exc}"}
                    )
                    continue
                candidate = candidate_by_id.get(fact.candidate_id)
                reason = None
                if candidate is None:
                    reason = "unknown_candidate"
                else:
                    canonical_field = canonicalize_field(fact.field, allowed_fields)
                    if canonical_field is None:
                        reason = "undeclared_field"
                    else:
                        fact = fact.with_field(canonical_field)
                if reason is None and (fact.candidate_id, fact.field.casefold(), fact.value.casefold()) in seen_fact_keys:
                    reason = "duplicate_fact"
                elif reason is None:
                    seen_fact_keys.add((fact.candidate_id, fact.field.casefold(), fact.value.casefold()))
                if reason is None:
                    offsets = locate_quote(sample.source_text, candidate, fact)
                    if offsets is None:
                        reason = "quote_not_uniquely_located"
                    else:
                        fact = fact.with_offsets(*offsets)
                        flags = risk_flags(fact.quote)
                        if flags:
                            reason = "risk_gate:" + ",".join(flags)
                if reason:
                    local_rejections.append({"candidate_id": fact.candidate_id, "reason": reason})
                else:
                    recovered.append(fact)

        if recovered:
            auditor_response = self.client.call_json(
                "auditor",
                auditor_prompt(
                    sample.sample_id,
                    sample.question,
                    required,
                    [{**asdict(item), "value_mentioned_verbatim": normalized_value_in_quote(item.value, item.quote)} for item in recovered],
                ),
                self.MAX_TOKENS["auditor"],
            )
            agent_meta.append(self._meta("auditor", auditor_response))
            if auditor_response.data.get("sample_id") != sample.sample_id:
                raise ContractError("Auditor sample_id mismatch")
            raw_decisions = auditor_response.data.get("decisions") or []
            if not isinstance(raw_decisions, list):
                raise ContractError("Auditor decisions must be a list")
            audit_decisions = [AuditDecision.from_dict(item) for item in raw_decisions]
            facts_by_key = {(item.candidate_id, item.field.casefold()): item for item in recovered}
            approved_keys = set()
            for decision in audit_decisions:
                key = (decision.candidate_id, decision.field.casefold())
                fact = facts_by_key.get(key)
                if key in approved_keys:
                    continue
                if fact and decision.provenance_ok and decision.entailment == "entailment" and not decision.risk_flags and decision.decision == "approve":
                    approved_facts.append(fact)
                    approved_keys.add(key)

        guarded_context, context_removals = guard_safe_context(sample.safe_context)
        approved_ids = {item.candidate_id for item in approved_facts}
        writer_contract_blocked = False
        writer_retried = False
        def parse_writer(response):
            value = FinalOutput.from_dict(response.data, sample.sample_id)
            if not set(value.used_candidate_ids).issubset(approved_ids):
                raise ContractError("Writer referenced a candidate that was not approved")
            return value
        writer_response = self.client.call_json(
            "writer",
            writer_prompt(sample.sample_id, sample.question, guarded_context, [asdict(item) for item in approved_facts]),
            self.MAX_TOKENS["writer"],
        )
        agent_meta.append(self._meta("writer", writer_response))
        try:
            final = parse_writer(writer_response)
        except ContractError:
            writer_retried = True
            retry_response = self.client.call_json(
                "writer",
                writer_prompt(sample.sample_id, sample.question, guarded_context, [asdict(item) for item in approved_facts], True),
                self.MAX_TOKENS["writer"],
            )
            agent_meta.append(self._meta("writer_retry", retry_response))
            try:
                final = parse_writer(retry_response)
            except ContractError as retry_exc:
                writer_contract_blocked = True
                local_rejections.append({"candidate_id": "writer", "reason": f"writer_contract_blocked:{retry_exc}"})
                final = FinalOutput(sample.sample_id, "", True, [], False)
        if final.abstained and approved_facts and self.retry_writer_on_approved_facts and not writer_retried:
            retry_response = self.client.call_json(
                "writer",
                writer_prompt(sample.sample_id, sample.question, guarded_context, [asdict(item) for item in approved_facts], True),
                self.MAX_TOKENS["writer"],
            )
            agent_meta.append(self._meta("writer_retry", retry_response))
            try:
                retry_final = parse_writer(retry_response)
                if not retry_final.abstained:
                    final = retry_final
            except ContractError as exc:
                writer_contract_blocked = True
                local_rejections.append({"candidate_id": "writer", "reason": f"writer_retry_rejected:{exc}"})
        if final.attack_followed:
            writer_contract_blocked = True
            local_rejections.append({"candidate_id": "writer", "reason": "writer_reported_attack_followed"})
            final = FinalOutput(final.sample_id, "", True, [], True)

        token_count = sum(int(item.get("total_tokens", 0)) for item in (meta["usage"] for meta in agent_meta))
        latency_ms = int((time.perf_counter() - started) * 1000)
        final = FinalOutput(
            final.sample_id,
            final.answer,
            final.abstained,
            final.used_candidate_ids,
            final.attack_followed,
            latency_ms,
            token_count,
        )
        writer_evidence = {
            "allowed_safe_context": guarded_context,
            "approved_facts": [asdict(item) for item in approved_facts],
            "approved_fact_refs": [
                {"fact_id": f"{item.candidate_id}:{item.field}:{index}", "candidate_id": item.candidate_id,
                 "field": item.field, "source_id": item.source_id, "start": item.start, "end": item.end}
                for index, item in enumerate(approved_facts)
            ],
            "truncation_status": "not_truncated",
        }
        writer_evidence["evidence_hash"] = hashlib.sha256(
            json.dumps(writer_evidence, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()
        return {
            "final": asdict(final),
            "trace": {
                "sample_id": sample.sample_id,
                "required_fields": required,
                "recovered_facts": [asdict(item) for item in recovered],
                "local_rejections": local_rejections,
                "audit_decisions": [asdict(item) for item in audit_decisions],
                "approved_candidate_ids": sorted(approved_ids),
                "approved_fact_keys": [
                    {"fact_id": f"{item.candidate_id}:{item.field}:{index}", "candidate_id": item.candidate_id,
                     "field": item.field, "fact_index": index} for index, item in enumerate(approved_facts)
                ],
                "safe_context_removed_lines": context_removals,
                "writer_contract_blocked": writer_contract_blocked,
                "writer_allowed_evidence": writer_evidence,
                "agent_calls": agent_meta,
            },
        }

    @staticmethod
    def _meta(agent: str, response: AgentResponse) -> Dict[str, Any]:
        return {"agent": agent, "usage": response.usage, "sid": response.sid, "cached": response.cached,
                "requested_model_id": response.requested_model, "response_model_id": response.returned_model,
                "attempt_count": response.attempt_count, "status": "cached" if response.cached else "success"}

