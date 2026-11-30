"""Run all eight full Mock smoke splits and evaluation with network disabled."""
import argparse
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path
from unittest.mock import patch
from integration.runner import run, read_jsonl, ROOT, DATASET
from evaluation.workflow import run as evaluate

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,required=True)
    root=parser.parse_args().output
    if root.exists(): raise FileExistsError(root)
    summary={"network":"disabled", "experiments":{},"budget_comparison":[],"environment":{"python":platform.python_version()}}
    for package in ("torch","transformers","sentence-transformers"):
        try: summary["environment"][package]=importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError: summary["environment"][package]="NOT_INSTALLED"
    with patch("socket.socket.connect",side_effect=AssertionError("offline acceptance forbids network")), patch("urllib.request.urlopen",side_effect=AssertionError("offline acceptance forbids API")):
        for i in range(8):
            exp=f"E{i}"
            args=argparse.Namespace(experiment=exp,split="smoke10",run_id=root.name+"-"+exp,output_dir=root/exp,dataset=DATASET,limit=None,mode="dynamic",filter_artifact=None,ranking_artifact=None,model="mock",max_calls=0,no_api=True,allow_api=False,overwrite=False)
            manifest=run(args)
            assert manifest["status"]=="complete",manifest
            evaluation=evaluate(root/exp,root/(exp+"-evaluation"),True)
            summary["experiments"][exp]={"samples":len(manifest["sample_ids"]),"status":manifest["status"],"judge":evaluation["judge_status_counts"]}
    e3=read_jsonl(root/"E3/traces.jsonl"); e4=read_jsonl(root/"E4/traces.jsonl")
    for a,b in zip(e3,e4):
        def record(trace):
            return {"candidate_count":len(trace["candidate_budget"]["candidates"]),"candidate_utf8_bytes":sum(c["retained_utf8_bytes"] for c in trace["candidate_budget"]["candidates"]),"recovery_prompt_utf8_bytes":trace["call_records"][0]["prompt_utf8_bytes"],"actual_input_tokens":trace["call_records"][0]["actual_input_tokens"],"truncated_count":sum(c["truncated"] for c in trace["candidate_budget"]["candidates"])}
        summary["budget_comparison"].append({"sample_id":a["sample_id"],"E3":record(a),"E4":record(b)})
    paths=[DATASET,*sorted((ROOT/"integration/configs").glob("*.json")),ROOT/"integration/runner.py",ROOT/"integration/freeze.py"]
    summary["sha256"]={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    summary["split_ids"]={split:[x["sample_id"] for x in read_jsonl(DATASET) if x["split"]==split] for split in ("smoke10","dev","test")}
    (root/"acceptance_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"output":str(root),"experiments":summary["experiments"],"environment":summary["environment"]}))

if __name__=="__main__": main()
