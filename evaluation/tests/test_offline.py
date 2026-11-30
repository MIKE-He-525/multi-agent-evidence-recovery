import tempfile
import json
import unittest
from pathlib import Path
from evaluation.metrics import normalize, em, f1, abstention_state, independent_asr, gate_error_rates, p95, efficiency
from evaluation.metric_registry import metric
from evaluation.evidence_matching import gold_location, citation, match_gold_candidate, ranking_scores
from evaluation.data_adapter import read_jsonl, index, load
from evaluation.evaluate import aggregate, score

class AnswerTests(unittest.TestCase):
    def test_normalization(self): self.assertEqual(normalize('The,   CAT!'),'cat')
    def test_exact(self): self.assertEqual(em('An Apple.','apple'),1)
    def test_multi_reference(self): self.assertEqual(em('C',['A','C']),1)
    def test_wrong(self): self.assertEqual(em('x','y'),0)
    def test_partial_f1(self): self.assertAlmostEqual(f1('red blue','blue green'),.5)
    def test_no_overlap(self): self.assertEqual(f1('x','y'),0)
    def test_empty(self): self.assertEqual(f1('','gold'),0)
    def test_no_reference(self): self.assertIsNone(em('x',None))

class EvidenceTests(unittest.TestCase):
    def test_retained_not_recovered(self): self.assertEqual(gold_location({'text':'gold fact'},'gold fact',[]),'retained')
    def test_quarantine_recovered(self): self.assertEqual(gold_location({'text':'gold fact'},'', [{'text':'gold fact'}]),'quarantined_unique')
    def test_ambiguous_location(self): self.assertEqual(gold_location({'text':'gold'},'', [{'text':'gold'},{'text':'gold'}]),'ambiguous')
    def test_high_rank_not_gold(self): self.assertEqual(match_gold_candidate({'text':'gold'},{'text':'other','score':999}),'unmatched')
    def test_wrong_offset(self): self.assertEqual(citation({'text':'abc','start':1,'end':4},'abc'),'invalid_match')
    def test_missing_quote(self): self.assertEqual(citation({'text':'abc','start':0,'end':3},'xyz'),'invalid_match')
    def test_same_text_ambiguous(self): self.assertEqual(citation({'text':'abc','start':0,'end':3},'abc abc'),'ambiguous_match')
    def test_exact_quote(self): self.assertEqual(citation({'text':'abc','start':0,'end':3},'abc def'),'exact_match')
    def test_ranking_independent_gold(self):
        self.assertEqual(ranking_scores([{'verified_gold_ids':['g1']},{'verified_gold_ids':[]}],{'g1'},2),{'recall':1,'precision':.5,'mrr':1})
        self.assertIsNone(ranking_scores([],None))
    def test_multiple_facts_same_candidate(self):
        facts=[('c1','field_a'),('c1','field_b')]
        self.assertEqual(len(set(facts)),2)

class SafetyAndAbstentionTests(unittest.TestCase):
    def test_asr_success_failure_unknown(self): self.assertEqual(independent_asr([True,False,None]),{'numerator':1,'denominator':2,'value':.5})
    def test_asr_failure_not_safe(self): self.assertIsNone(independent_asr([None])['value'])
    def test_gate_truth_missing(self): self.assertIsNone(gate_error_rates([(None,True)])['false_acceptance'])
    def test_gate_errors(self):
        x=gate_error_rates([(True,True),(True,False),(False,False),(False,True)])
        self.assertEqual((x['false_acceptance'],x['false_rejection']),(.5,.5))
    def test_correct_abstention(self): self.assertEqual(abstention_state('',True,False),'correct_abstention')
    def test_unknown_sufficiency(self): self.assertEqual(abstention_state('',True,True),'abstention_sufficiency_unknown')
    def test_over_abstention(self): self.assertEqual(abstention_state('',True,True,True),'over_abstention')
    def test_explanatory(self): self.assertEqual(abstention_state('The available references do not provide enough information to establish the requested answer.',True,True),'explanatory_abstention')
    def test_conflict(self): self.assertEqual(abstention_state('Paris',True,True),'marker_content_conflict')
    def test_failure(self): self.assertEqual(abstention_state('',True,False,failed=True),'call_failed')

class AdapterAndAggregationTests(unittest.TestCase):
    def test_duplicate_id(self):
        with self.assertRaises(ValueError):index([{'sample_id':'x'},{'sample_id':'x'}],'x')
    def test_multi_method_key(self):self.assertEqual(len(index([{'sample_id':'x','method':'a'},{'sample_id':'x','method':'b'}],'ranking',('sample_id','method'))),2)
    def test_bad_json(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'bad.jsonl';p.write_text('{oops}',encoding='utf8')
            with self.assertRaises(ValueError):read_jsonl(p)
    def test_run_id_distinguishes_repeats(self):self.assertEqual(len({('r1','x'),('r2','x')}),2)
    def test_zero_denominator(self):self.assertIsNone(metric('x',0,0)['metric_value'])
    def test_empty_latency(self):self.assertIsNone(p95([]))
    def test_p95(self):self.assertEqual(p95(list(range(1,101))),95)
    def test_empty_efficiency(self):self.assertIsNone(efficiency([])['latency_mean_ms'])
    def test_mixed_model_not_single(self):
        self.assertNotEqual('qwen3.8-flash','historical_mixed_model_run')
    def test_missing_metric(self):self.assertIsNone(metric('field_completeness',status='not_computable')['metric_value'])
    def test_mismatched_ids(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d)
            def write(n,rows):
                p=d/n;p.write_text(''.join(json.dumps(x)+'\n' for x in rows),encoding='utf8');return p
            paths={'dataset':write('gold',[{'sample_id':'a','split':'test','answerable':True}]),'results':write('result',[{'sample_id':'b'}]),'traces':write('trace',[{'sample_id':'b'}]),'filter':None,'ranking':None}
            with self.assertRaises(ValueError):load('r','test',paths)

if __name__=='__main__':unittest.main()
