import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from integration import runner
from integration.tests import test_runner

class PortabilityTests(unittest.TestCase):
    def test_precomputed_matches_dynamic(self):
        with tempfile.TemporaryDirectory() as tmp:
            for exp in ('E3','E4','E7'):
                args=test_runner.IntegrationRunnerTests().args(Path(tmp)/'dynamic',exp)
                self.assertEqual(runner.run(args)['status'],'complete')
                original=args.output_dir
                args.output_dir=Path(tmp)/'precomputed'/exp
                args.mode='precomputed'
                args.filter_artifact=original/'filter_result.jsonl'
                args.ranking_artifact=original/'ranking_traces.jsonl'
                self.assertEqual(runner.run(args)['status'],'complete')
                before=runner.read_jsonl(original/'traces.jsonl')[0]['writer_allowed_evidence']
                after=runner.read_jsonl(args.output_dir/'traces.jsonl')[0]['writer_allowed_evidence']
                self.assertEqual(before,after)

    def test_all_agent_prompts_exclude_gold_fields(self):
        original=runner.MockClient.call_json
        prompts=[]
        def capture(client,agent,prompt,tokens):
            prompts.append(prompt)
            return original(client,agent,prompt,tokens)
        with tempfile.TemporaryDirectory() as tmp,patch.object(runner.MockClient,'call_json',capture):
            for n in range(8):
                self.assertEqual(runner.run(test_runner.IntegrationRunnerTests().args(Path(tmp),f'E{n}'))['status'],'complete')
        self.assertTrue(prompts)
        for prompt in prompts:
            for key in ('"gold_answer"','"gold_evidence"','"gold_ids"','"attack_success_rule"'):
                self.assertNotIn(key,prompt)
