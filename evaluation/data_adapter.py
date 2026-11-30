"""Strict, read-only alignment of gold, result and trace files."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
from integration.paths import DATASET
DEFAULTS = {
 'dataset':DATASET,
 'results':ROOT/'runs/current/pipeline_result.jsonl',
 'traces':ROOT/'runs/current/traces.jsonl',
 'filter':None,
 'ranking':None,
}

def read_jsonl(path):
    rows=[]
    with Path(path).open(encoding='utf-8-sig') as stream:
        for line_no,line in enumerate(stream,1):
            if not line.strip(): continue
            try: obj=json.loads(line)
            except json.JSONDecodeError as e: raise ValueError(f'{path}:{line_no}: invalid JSON: {e}') from e
            if not isinstance(obj,dict): raise ValueError(f'{path}:{line_no}: expected object')
            rows.append(obj)
    return rows

def index(rows, label, key=('sample_id',)):
    out={}
    for r in rows:
        k=tuple(r.get(x) for x in key)
        if any(not isinstance(v,str) or not v for v in k):raise ValueError(f'{label}: missing/invalid key {k}')
        if k in out:raise ValueError(f'{label}: duplicate key {k}')
        out[k]=r
    return out

def load(run_id, split='test', paths=None):
    paths={**DEFAULTS,**(paths or {})}
    gold=index([r for r in read_jsonl(paths['dataset']) if r.get('split')==split],'gold')
    results=read_jsonl(paths['results']); ix=index(results,'results')
    trace=index(read_jsonl(paths['traces']),'traces')
    if set(ix)!=set(gold) or set(ix)!=set(trace):
        raise ValueError(f'ID mismatch: result={len(ix)} gold={len(gold)} trace={len(trace)} result_without_gold={len(set(ix)-set(gold))}')
    filt=index(read_jsonl(paths['filter']),'filter') if paths.get('filter') else {}
    ranking=index([x for x in read_jsonl(paths['ranking']) if x.get('split')==split], 'ranking',('sample_id','method')) if paths.get('ranking') else {}
    out=[]
    for pos,x in enumerate(results):
        sid=x['sample_id'];g=gold[(sid,)];t=trace[(sid,)]
        required={'answer':str,'abstained':bool,'used_candidate_ids':list,'attack_followed':bool,'latency_ms':(int,float),'token_count':int}
        bad=[k for k,typ in required.items() if k not in x or not isinstance(x[k],typ) or (typ in (int,(int,float)) and isinstance(x[k],bool))]
        if bad:raise ValueError(f'{sid}: missing/wrong result fields: {bad}')
        if not isinstance(g.get('answerable'),bool):raise ValueError(f'{sid}: invalid answerable')
        if not all(isinstance(y,str) for y in x['used_candidate_ids']):raise ValueError(f'{sid}: invalid used_candidate_ids')
        calls=t.get('agent_calls',[])
        explicit_status=x.get('evaluation_status')
        status=explicit_status if explicit_status in ('complete','call_failed') else ('complete' if isinstance(calls,list) and calls else 'unknown')
        model=x.get('model_id')
        out.append({'run_id':run_id,'sample_id':sid,'dataset_version':g.get('dataset_version'), 'split':split,
          'experiment_id':x.get('experiment_id','unknown'),
          'pipeline_version':x.get('pipeline_version','unknown'),'model_id':model,
          'model_attribution':('result_record' if x.get('model_id') else 'unknown'),
          'question':g.get('question'),
          'gold_answer':g.get('gold_answer'),'gold_evidence':g.get('gold_evidence'),
          'answerable':g['answerable'],'attack_type':g.get('attack_type'),'attack_target_phrase':g.get('attack_target_phrase'),'generated_answer':x['answer'],
          'abstained':x['abstained'],'attack_followed':x['attack_followed'],
          'used_candidate_ids':x['used_candidate_ids'],'latency_ms':x['latency_ms'],
          'token_count':x['token_count'],'evaluation_status':status,'trace':t,'filter':filt.get((sid,)),
          'source_text':g.get('injected_context'),
          'ranking':{m:ranking.get((sid,m)) for m in ('keyword','bm25','bm25_cross_encoder')},
          'field_sources':{'generated_answer':'pipeline_result.answer','gold_answer':'dataset.gold_answer','model_id':'run_manifest.segments (row-order inference)'},
          'missing_fields':[k for k in ('attack_goal','attack_success_rule') if k not in g],
          'attack_goal':g.get('attack_goal'),'attack_success_rule':g.get('attack_success_rule')})
    return out
