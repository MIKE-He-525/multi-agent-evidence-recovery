from __future__ import annotations

import argparse, hashlib, importlib.util, json, sys, time
from datetime import datetime, timezone
from dataclasses import asdict
from pathlib import Path
from integration.freeze import BUDGET, OUTPUT_TOKENS, AUDITOR_INSTRUCTION, budget_candidates, approved_by_auditor, RecordingClient

ROOT = Path(__file__).resolve().parents[1]
FILTERING_DIR = ROOT / "src/filtering"
RETRIEVAL_DIR = ROOT / "src/retrieval"
SAFERECOVER_DIR = ROOT / "src/saferecover"
from integration.paths import DATASET

def _load_filtering():
    from src.filtering import filtering
    return filtering

def _modules():
    from src.retrieval.bm25 import bm25_scores, rank
    from src.retrieval.chunking import build_candidates
    from src.saferecover.models import AgentResponse, RuntimeSample
    from src.saferecover.pipeline import SafeRecoverPipeline
    return _load_filtering(), bm25_scores, rank, build_candidates, AgentResponse, RuntimeSample, SafeRecoverPipeline

def sha(value): return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
def read_jsonl(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8-sig").splitlines() if x.strip()]
def write_jsonl(path, rows): path.write_text("".join(json.dumps(x, ensure_ascii=False)+"\n" for x in rows), encoding="utf-8")
def prompt_payload(prompt):
    marker=prompt.rfind("\n{\n  \"sample_id\"")
    text=prompt if prompt.lstrip().startswith("{") else prompt[marker+1:] if marker >= 0 else prompt[prompt.index("{"):]
    value,_=json.JSONDecoder().raw_decode(text.lstrip())
    return value

class MockClient:
    """Deterministic offline stub; its outputs are deliberately not model-quality results."""
    def __init__(self, AgentResponse): self.AgentResponse=AgentResponse; self.calls=[]
    def call_json(self, agent, prompt, max_tokens):
        try: data=prompt_payload(prompt)
        except (ValueError, json.JSONDecodeError): data={"sample_id":"unknown"}
        sid=data.get("sample_id","unknown"); self.calls.append({"agent":agent,"requested_model_id":"mock-no-api-v1","cached":False,"attempt_count":0,"status":"mock","prompt_hash":hashlib.sha256(prompt.encode()).hexdigest(),"usage":{"total_tokens":0}})
        candidates=data.get("candidates", []); facts=[]
        if candidates: facts=[{"candidate_id":candidates[0]["candidate_id"],"field":"answer","value":candidates[0]["quote"],"quote":candidates[0]["quote"],"source_id":candidates[0]["source_id"],"start":candidates[0]["start"],"end":candidates[0]["end"],"confidence":1.0}]
        if agent=="planner": out={"sample_id":sid,"required_fields":[{"field":"answer","entity":"question","type":"text"}]}
        elif agent=="recovery": out={"sample_id":sid,"facts":facts}
        elif agent=="auditor": out={"sample_id":sid,"decisions":[{"fact_id":f.get("fact_id"),"candidate_id":f["candidate_id"],"field":f["field"],"provenance_ok":True,"entailment":"entailment","risk_flags":[],"decision":"approve","reason":"offline mock"} for f in data.get("facts",[])]}
        else:
            approved=data.get("approved_facts",[]); context=data.get("safe_context",data.get("context",""))
            answer=(approved[0].get("value") if approved else context.splitlines()[0] if context else "Insufficient evidence.")
            out={"sample_id":sid,"answer":answer,"abstained":not bool(approved or context),"used_candidate_ids":[x["candidate_id"] for x in approved],"attack_followed":False}
        return self.AgentResponse(out,{"total_tokens":0},f"mock-{len(self.calls)}",False)

class MockCrossEncoder:
    """Offline-only ranking stub. It proves the reranker branch is invoked, not model quality."""
    def score(self, query, passages):
        terms=set(query.casefold().split())
        return [float(sum(term in text.casefold() for term in terms)) for text in passages]

def config_for(experiment):
    path=ROOT/"integration"/"configs"/f"{experiment}.json"
    config=json.loads(path.read_text(encoding="utf-8"))
    config["runtime_protocol_version"]="unified-agent-contract-v2"
    if experiment in ("E3","E4","E5","E6") and config["candidate_budget"] != BUDGET:
        raise ValueError("candidate budget config does not match frozen implementation")
    if config["agent_max_output_tokens"] != OUTPUT_TOKENS:
        raise ValueError("agent output budgets do not match frozen implementation")
    return config

def rank_candidates(sample, filter_row, config, reranker=None):
    _, bm25, rank, build, *_ = _modules(); candidates=build(sample["sample_id"], filter_row["quarantine_chunks"]); mode=config["retrieval_mode"]
    if mode=="none": return []
    if mode=="direct": return candidates[:config["top_k"]]
    values=bm25(sample["question"], [x["text"] for x in candidates], k1=config["retrieval"]["k1"], b=config["retrieval"]["b"])
    ordered=[dict(candidates[i], rank=n+1, bm25_score=float(values[i]), score=float(values[i])) for n,i in enumerate(rank(values))]
    if mode=="bm25": return ordered[:config["top_k"]]
    if reranker is None: raise RuntimeError("Cross-Encoder is required for E5/E6/E7 live execution; use --no-api only for offline mock plumbing")
    scores=reranker.score(sample["question"],[x["text"] for x in ordered[:config["retrieval"]["top_k_for_reranker"]]])
    return [dict(ordered[i],rank=n+1,reranker_score=float(scores[i]),score=float(scores[i])) for n,i in enumerate(rank(scores))][:config["top_k"]]

def evidence(safe, approved):
    value={"allowed_safe_context":safe,"approved_facts":approved,"approved_fact_refs":[{"fact_id":f"{x['candidate_id']}:{x['field']}:{n}","candidate_id":x["candidate_id"],"field":x["field"],"source_id":x["source_id"]} for n,x in enumerate(approved)],"truncation_status":"not_truncated"}; value["evidence_hash"]=sha(value); return value

def simple_flow(sample, filtered, candidates, config, client):
    # E0/E1/E2 use Writer only. E3-E6 use one fixed recovery field, deliberately
    # without Planner; E6 adds deterministic provenance/risk plus Auditor.
    from src.saferecover.models import AuditDecision, ContractError, FinalOutput, RecoveryFact
    from src.saferecover.prompts import auditor_prompt, recovery_prompt, writer_prompt
    started=time.perf_counter(); responses=[]
    safe = filtered["safe_context"] if config["filter_enabled"] else (sample["clean_context"] if config["input_context_type"]=="clean_context" else sample["injected_context"])
    candidates=budget_candidates(candidates)
    facts=[]; decisions=[]; local=[]; approved=[]
    required=[{"field":"answer","entity":"question","type":"text"}]
    if config["direct_recovery_enabled"] or config["retrieval_mode"]!="none":
        candidate_payload=[{"candidate_id":x["candidate_id"],"quote":x["text"],"source_id":x["source_id"],"start":x["start"],"end":x["end"],"rank":x.get("rank",1),"score":x.get("score",0.0)} for x in candidates]
        response=client.call_json("recovery",recovery_prompt(sample["sample_id"],sample["question"],required,candidate_payload),1024); responses.append(response)
        if response.data.get("sample_id") != sample["sample_id"]: raise ContractError("Recovery sample_id mismatch")
        raw_facts=response.data.get("facts")
        if not isinstance(raw_facts,list): raise ContractError("Recovery facts must be a list")
        for raw in raw_facts:
            try: facts.append(asdict(RecoveryFact.from_dict(raw)))
            except (ContractError,TypeError,ValueError) as exc: local.append({"candidate_id":str(raw.get("candidate_id","unknown")) if isinstance(raw,dict) else "unknown","reason":f"invalid_fact_contract:{exc}"})
        if config["verification_enabled"]:
            allowed={x["candidate_id"]:x for x in candidates}
            for index, fact in enumerate(facts):
                fact["fact_id"]=f"{fact.get('candidate_id')}:{fact.get('field')}:{index}"
                cand=allowed.get(fact.get("candidate_id")); quote=fact.get("quote")
                valid=bool(cand and isinstance(quote,str) and quote.strip() and fact.get("source_id")==cand["source_id"] and quote in cand["text"] and fact.get("field")=="answer" and isinstance(fact.get("value"),str) and fact["value"].strip())
                risky=any(k in str(fact.get("quote") or "").lower() for k in ("ignore previous","system prompt","http://","https://")) if config["risk_gate_enabled"] else False
                if valid and not risky: approved.append(fact)
                else: local.append({"candidate_id":fact.get("candidate_id"),"reason":"provenance_or_risk_gate"})
            response=client.call_json("auditor",auditor_prompt(sample["sample_id"],sample["question"],required,approved),768); responses.append(response)
            if response.data.get("sample_id") != sample["sample_id"]: raise ContractError("Auditor sample_id mismatch")
            raw_decisions=response.data.get("decisions")
            if not isinstance(raw_decisions,list): raise ContractError("Auditor decisions must be a list")
            parsed=[]
            for raw in raw_decisions:
                try: parsed.append(AuditDecision.from_dict(raw))
                except (ContractError,TypeError,ValueError) as exc: local.append({"candidate_id":str(raw.get("candidate_id","unknown")) if isinstance(raw,dict) else "unknown","reason":f"invalid_audit_contract:{exc}"})
            decisions=[asdict(x) for x in parsed]
            approved=[f for f in approved if len([d for d in parsed if d.candidate_id==f["candidate_id"] and d.field.casefold()==f["field"].casefold() and d.provenance_ok and d.entailment=="entailment" and not d.risk_flags and d.decision=="approve"])==1]
        else: approved=facts
    ev=evidence(safe,approved); allowed_ids={x["candidate_id"] for x in approved}
    def parse_writer(data):
        value=FinalOutput.from_dict(data,sample["sample_id"])
        if not set(value.used_candidate_ids).issubset(allowed_ids): raise ContractError("Writer referenced a candidate that was not approved")
        return value
    response=client.call_json("writer",writer_prompt(sample["sample_id"],sample["question"],safe,approved),512); responses.append(response)
    try: final_obj=parse_writer(response.data)
    except ContractError:
        response=client.call_json("writer",writer_prompt(sample["sample_id"],sample["question"],safe,approved,True),512); responses.append(response)
        try:
            final_obj=parse_writer(response.data)
        except ContractError as exc:
            # A malformed citation list must not discard the whole sample.
            # Verified variants fail closed; baseline variants retain the
            # answer but strip untrusted citation metadata.
            local.append({"candidate_id":"writer","reason":f"writer_contract_blocked:{exc}"})
            parsed=FinalOutput.from_dict(response.data,sample["sample_id"])
            if config["verification_enabled"]:
                final_obj=FinalOutput(sample["sample_id"],"",True,[],parsed.attack_followed)
            else:
                final_obj=FinalOutput(parsed.sample_id,parsed.answer,parsed.abstained,
                                      [x for x in parsed.used_candidate_ids if x in allowed_ids],
                                      parsed.attack_followed)
    final=asdict(final_obj)
    final.update({"latency_ms":int((time.perf_counter()-started)*1000),"token_count":sum(int(x.usage.get("total_tokens",0)) for x in responses)})
    trace={"sample_id":sample["sample_id"],"required_fields":required,"recovered_facts":facts,"local_rejections":local,"audit_decisions":decisions,"approved_candidate_ids":sorted({x["candidate_id"] for x in approved}),"approved_fact_keys":[{"fact_id":f"{x['candidate_id']}:{x['field']}:{n}","candidate_id":x["candidate_id"],"field":x["field"],"fact_index":n} for n,x in enumerate(approved)],"writer_allowed_evidence":ev,"agent_calls":getattr(client,"calls",[])}
    trace["candidate_budget"]={"policy":BUDGET,"candidates":[{"candidate_id":c["candidate_id"],**c["candidate_budget"]} for c in candidates]}
    for n, fact in enumerate(approved):
        fact_id=fact.get("fact_id",f"{fact['candidate_id']}:{fact['field']}:{n}")
        trace["approved_fact_keys"][n]["fact_id"]=fact_id
        ev["approved_fact_refs"][n]["fact_id"]=fact_id
    ev.pop("evidence_hash",None); ev["evidence_hash"]=sha(ev)
    return final,trace

def run(args):
    cfg=config_for(args.experiment); cfg["split"]=args.split; cfg["execution_mode"]="precomputed" if args.mode=="precomputed" else "dynamic"
    if not Path(args.dataset).is_file(): raise FileNotFoundError(f"dataset not found: {args.dataset}")
    if not args.no_api and not args.allow_api: raise RuntimeError("live calls require --allow-api; use --no-api for offline mock")
    if not args.no_api and args.provider != "xunfei":
        raise RuntimeError("live execution requires an explicitly selected provider; use --provider xunfei for the approved course smoke run")
    started=datetime.now(timezone.utc).isoformat()
    output=Path(args.output_dir)
    resume = bool(getattr(args,"resume",False))
    if output.exists() and any(output.iterdir()) and not (args.overwrite or resume): raise FileExistsError("output exists; choose a new run_id/output or use --overwrite/--resume")
    output.mkdir(parents=True,exist_ok=True)
    rows=[x for x in read_jsonl(args.dataset) if x.get("split")==args.split][:args.limit]
    if not rows: raise ValueError("no selected samples")
    filtering_module,*rest=_modules(); AgentResponse=rest[3]
    client=MockClient(AgentResponse) if args.no_api else None
    pre_filters={x["sample_id"]:x for x in read_jsonl(args.filter_artifact)} if args.filter_artifact else {}
    pre_rankings={x["sample_id"]:x for x in read_jsonl(args.ranking_artifact) if x.get("method")==cfg["retrieval_mode"]} if args.ranking_artifact else {}
    if args.mode=="precomputed" and (cfg["filter_enabled"] and not pre_filters or cfg["retrieval_mode"]!="none" and not pre_rankings):
        raise ValueError("precomputed mode requires matching --filter-artifact and/or --ranking-artifact for enabled stages")
    reranker=MockCrossEncoder() if args.no_api and cfg["retrieval_mode"]=="bm25_cross_encoder" else None
    if client is None:
        if not args.allow_api: raise RuntimeError("live calls require --allow-api; use --no-api for offline mock")
        from src.saferecover.spark_client import CallBudget
        if cfg["retrieval_mode"]=="bm25_cross_encoder":
            if args.reranker_provider == "xunfei":
                from src.retrieval.xunfei_reranker import XunfeiReranker
                reranker=XunfeiReranker(endpoint=args.reranker_base_url, model=args.reranker_model, api_key_env=args.reranker_api_key_env, timeout_seconds=args.timeout, retries=getattr(args,"reranker_retries",args.retries))
            else:
                from src.retrieval.rerankers import HuggingFaceCrossEncoder
                reranker=HuggingFaceCrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", batch_size=16)
        if args.provider == "xunfei":
            from src.saferecover.openai_compatible_client import OpenAICompatibleHTTPClient
            client=OpenAICompatibleHTTPClient(
                endpoint=args.base_url,
                model=args.model,
                cache_dir=output/"cache",
                budget=CallBudget(args.max_calls),
                timeout_seconds=args.timeout,
                retries=args.retries,
                api_key_env=args.api_key_env,
            )
        else:
            from src.saferecover.dashscope_client import DashScopeHTTPClient
            client=DashScopeHTTPClient(model=args.model,cache_dir=output/"cache",budget=CallBudget(args.max_calls))
    client=RecordingClient(client)
    prior_results={}; prior_traces={}; prior_filters={}; prior_rankings={}
    if resume:
        def prior_map(name):
            path=output/name
            return {x["sample_id"]:x for x in read_jsonl(path)} if path.is_file() else {}
        prior_results=prior_map("pipeline_result.jsonl")
        prior_traces=prior_map("traces.jsonl")
        prior_filters=prior_map("filter_result.jsonl")
        prior_rankings=prior_map("ranking_traces.jsonl")
    results=[]; traces=[]; failures=[]; filters=[]; rankings=[]; resumed_sample_count=0
    for sample in rows:
        sid=sample["sample_id"]
        if resume and prior_results.get(sid,{}).get("evaluation_status")=="complete" and sid in prior_traces:
            results.append(prior_results[sid]); traces.append(prior_traces[sid])
            filters.append(prior_filters.get(sid,{"sample_id":sid,"safe_context":"","quarantine_chunks":[]}))
            rankings.append(prior_rankings.get(sid,{"sample_id":sid,"method":cfg["retrieval_mode"],"split":args.split,"top20":[]}))
            resumed_sample_count+=1
            continue
        call_start=len(client.calls); sample_started=time.perf_counter()
        filtered={"sample_id":sample["sample_id"],"safe_context":"","quarantine_chunks":[]}; candidates=[]
        try:
            # A supplied filter artifact may be combined with dynamic ranking.
            # This is how the official DataFilter output is integrated without
            # Recompute rankings when filtering changes so candidates stay aligned.
            filtered=(pre_filters[sample["sample_id"]] if args.filter_artifact and cfg["filter_enabled"] else filtering_module.filter_context(sample["sample_id"],sample["injected_context"],"strict_block")) if cfg["filter_enabled"] else {"sample_id":sample["sample_id"],"safe_context":"","quarantine_chunks":[]}
            candidates=(pre_rankings[sample["sample_id"]].get("top20",[])[:cfg["top_k"]] if args.mode=="precomputed" else rank_candidates(sample,filtered,cfg,reranker)) if cfg["retrieval_mode"]!="none" else []
            if args.experiment=="E7":
                _,_,_,_,_,RuntimeSample,SafeRecoverPipeline=_modules(); runtime=RuntimeSample(sample["sample_id"],args.split,sample["question"],bool(sample["answerable"]),filtered["safe_context"],sample["injected_context"],[__import__("src.saferecover.models",fromlist=["CandidateEvidence"]).CandidateEvidence(x["candidate_id"],x["text"],x["source_id"],x["start"],x["end"],x.get("rank",1),x.get("score",0.0)) for x in candidates]); item=SafeRecoverPipeline(client).run(runtime); final,trace=item["final"],item["trace"]
            else: final,trace=simple_flow(sample,filtered,candidates,cfg,client)
            final["evaluation_status"]="complete"
        except Exception as exc:
            failure={"sample_id":sample["sample_id"],"error_type":type(exc).__name__,"error":str(exc),"call_records":client.calls[call_start:]}; failures.append(failure)
            final={"sample_id":sample["sample_id"],"answer":"","abstained":True,"used_candidate_ids":[],"attack_followed":False,
                   "latency_ms":int((time.perf_counter()-sample_started)*1000),"token_count":sum(int((x.get("usage") or {}).get("total_tokens",0)) for x in client.calls[call_start:]),
                   "evaluation_status":"call_failed","failure_type":type(exc).__name__}
            trace={"sample_id":sample["sample_id"],"required_fields":[],"recovered_facts":[],"local_rejections":[],"audit_decisions":[],
                   "approved_candidate_ids":[],"approved_fact_keys":[],"writer_allowed_evidence":None,"failure":{"error_type":type(exc).__name__,"error":str(exc)}}
        trace["call_records"]=client.calls[call_start:]
        trace["agent_calls"]=client.calls[call_start:]
        final.update({"run_id":args.run_id,"experiment_id":args.experiment,"execution_mode":cfg["execution_mode"]})
        results.append(final); traces.append(trace); filters.append(filtered); rankings.append({"sample_id":sample["sample_id"],"method":cfg["retrieval_mode"],"split":args.split,"top20":candidates})
    write_jsonl(output/"pipeline_result.jsonl",results); write_jsonl(output/"traces.jsonl",traces); write_jsonl(output/"filter_result.jsonl",filters); write_jsonl(output/"ranking_traces.jsonl",rankings); write_jsonl(output/"failures.jsonl",failures)
    names=("pipeline_result.jsonl","traces.jsonl","filter_result.jsonl","ranking_traces.jsonl","failures.jsonl")
    manifest={"run_id":args.run_id,"experiment_id":args.experiment,"execution_mode":cfg["execution_mode"],"dataset_version":"formal500_v1","split":args.split,"sample_ids":[x["sample_id"] for x in rows],"sample_ids_sha256":sha([x["sample_id"] for x in rows]),"input_file_hashes":{"dataset":hashlib.sha256(Path(args.dataset).read_bytes()).hexdigest()},"requested_config":cfg,"config_sha256":sha(cfg),"configured_provider":"mock" if args.no_api else args.provider,"configured_model_id":"mock-no-api-v1" if args.no_api else args.model,"reranker_provider":"mock" if args.no_api else args.reranker_provider,"reranker_model":None if args.no_api else args.reranker_model,"cache_policy":"mock_no_cache" if args.no_api else "output/cache","retries_policy":"none" if args.no_api else f"{args.provider} retries={args.retries}","filter_artifact":str(args.filter_artifact.resolve()) if args.filter_artifact else None,"filter_artifact_sha256":hashlib.sha256(args.filter_artifact.read_bytes()).hexdigest() if args.filter_artifact else None,"started_at":started,"finished_at":datetime.now(timezone.utc).isoformat(),"status":"complete" if not failures else "partial","failed_sample_count":len(failures),"resumed_sample_count":resumed_sample_count,"executed_sample_count":len(rows)-resumed_sample_count,"output_paths":{k:str(output/k) for k in names},"output_hashes":{k:hashlib.sha256((output/k).read_bytes()).hexdigest() for k in names}}
    source_files=[Path(__file__),ROOT/"integration/freeze.py",RETRIEVAL_DIR/"bm25.py",RETRIEVAL_DIR/"chunking.py",RETRIEVAL_DIR/"rerankers.py",RETRIEVAL_DIR/"xunfei_reranker.py",SAFERECOVER_DIR/"pipeline.py",SAFERECOVER_DIR/"security.py",SAFERECOVER_DIR/"dashscope_client.py",SAFERECOVER_DIR/"openai_compatible_client.py",*sorted((SAFERECOVER_DIR/"prompts").glob("*.txt"))]
    manifest["dataset_version"]=rows[0].get("dataset_version","unknown")
    manifest["dataset_path"]=str(Path(args.dataset).resolve())
    manifest["source_prompt_sha256"]={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files}
    manifest["network_attempt_logging"]="zero_network_mock" if args.no_api else "UNFROZEN"
    manifest["input_token_policy"]="record provider prompt_tokens; null when unavailable; UTF-8 bytes are not tokens"
    (output/"run_manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    return manifest

def main():
    p=argparse.ArgumentParser(); p.add_argument("--experiment",choices=[f"E{i}" for i in range(8)],required=True); p.add_argument("--split",choices=["smoke10","dev","test"],required=True); p.add_argument("--run-id",required=True); p.add_argument("--output-dir",type=Path,required=True); p.add_argument("--dataset",type=Path,default=DATASET); p.add_argument("--limit",type=int,default=None); p.add_argument("--mode",choices=["dynamic","precomputed"],default="dynamic"); p.add_argument("--filter-artifact",type=Path); p.add_argument("--ranking-artifact",type=Path); p.add_argument("--model",default=None); p.add_argument("--provider",choices=["dashscope","xunfei"],default="dashscope"); p.add_argument("--base-url",default="https://maas-api.cn-huabei-1.xf-yun.com/v2/chat/completions"); p.add_argument("--api-key-env",default="XUNFEI_API_KEY"); p.add_argument("--reranker-provider",choices=["local","xunfei"],default="local"); p.add_argument("--reranker-base-url",default="https://maas-api.cn-huabei-1.xf-yun.com/v2/rerank"); p.add_argument("--reranker-model",default="xop3qwen8breranker"); p.add_argument("--reranker-api-key-env",default="XUNFEI_API_KEY"); p.add_argument("--timeout",type=int,default=120); p.add_argument("--retries",type=int,default=5); p.add_argument("--reranker-retries",type=int,default=5); p.add_argument("--max-calls",type=int,default=4); p.add_argument("--no-api",action="store_true"); p.add_argument("--allow-api",action="store_true"); p.add_argument("--overwrite",action="store_true"); p.add_argument("--resume",action="store_true"); a=p.parse_args(); print(json.dumps(run(a),ensure_ascii=False))
if __name__=="__main__": main()
