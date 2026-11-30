import json, tempfile, unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch
from integration.runner import DATASET, run
from evaluation.workflow import run as evaluate_run

class IntegrationRunnerTests(unittest.TestCase):
    def args(self, root, experiment):
        return Namespace(experiment=experiment, split="smoke10", run_id="test-"+experiment,
          output_dir=root/experiment, dataset=DATASET, limit=1, mode="dynamic",
          filter_artifact=None, ranking_artifact=None, model="mock", max_calls=8,
          no_api=True, allow_api=False, overwrite=False, provider="dashscope",
          base_url="", api_key_env="XUNFEI_API_KEY", reranker_provider="local",
          reranker_base_url="", reranker_model="mock", reranker_api_key_env="XUNFEI_API_KEY",
          timeout=10, retries=0, reranker_retries=0, resume=False)
    def test_every_experiment_has_a_distinct_complete_mock_path(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); manifests=[]
            for n in range(8):
                manifest=run(self.args(root, "E"+str(n))); manifests.append(manifest)
                self.assertEqual(manifest["status"], "complete")
                self.assertTrue((root/("E"+str(n))/"pipeline_result.jsonl").is_file())
                trace=json.loads((root/("E"+str(n))/"traces.jsonl").read_text(encoding="utf-8"))
                self.assertIn("writer_allowed_evidence", trace)
            self.assertNotEqual(manifests[3]["requested_config"]["retrieval_mode"], manifests[4]["requested_config"]["retrieval_mode"])
            self.assertFalse(manifests[5]["requested_config"]["verification_enabled"])
            self.assertTrue(manifests[6]["requested_config"]["verification_enabled"])
            self.assertTrue(manifests[7]["requested_config"]["planner_enabled"])

    def test_failed_sample_gets_placeholder_and_remains_evaluable(self):
        from integration import runner
        original=runner.MockClient.call_json
        failed={"done":False}
        def fail_once(client,agent,prompt,max_tokens):
            if agent=="writer" and not failed["done"]:
                failed["done"]=True
                raise RuntimeError("controlled failure")
            return original(client,agent,prompt,max_tokens)
        with tempfile.TemporaryDirectory() as directory, patch.object(runner.MockClient,"call_json",fail_once):
            root=Path(directory); args=self.args(root,"E0"); args.limit=None
            manifest=run(args)
            self.assertEqual(manifest["status"],"partial")
            results=runner.read_jsonl(root/"E0"/"pipeline_result.jsonl")
            self.assertEqual(len(results),10)
            self.assertEqual(results[0]["evaluation_status"],"call_failed")
            summary=evaluate_run(root/"E0",root/"E0-evaluation")
            self.assertEqual(summary["sample_count"],10)

    def test_resume_keeps_successes_and_retries_only_failures(self):
        from integration import runner
        original=runner.MockClient.call_json
        failed={"done":False}
        def fail_once(client,agent,prompt,max_tokens):
            if agent=="writer" and not failed["done"]:
                failed["done"]=True
                raise RuntimeError("controlled failure")
            return original(client,agent,prompt,max_tokens)
        with tempfile.TemporaryDirectory() as directory, patch.object(runner.MockClient,"call_json",fail_once):
            root=Path(directory); args=self.args(root,"E0"); args.limit=None
            self.assertEqual(run(args)["status"],"partial")
        # Run the resume outside the patched failure and verify that nine
        # successful rows were reused while the failed row was regenerated.
            args.resume=True; args.overwrite=True
            manifest=run(args)
            self.assertEqual(manifest["status"],"complete")
            self.assertEqual(manifest["resumed_sample_count"],9)
            self.assertEqual(manifest["executed_sample_count"],1)

if __name__ == "__main__": unittest.main()
