import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.retrieval.bm25 import bm25_scores, keyword_overlap_scores, rank
from src.retrieval.chunking import build_candidates
from src.retrieval.evaluation import annotate_candidates, evaluate_ranking
from src.retrieval.query_builder import build_query


class RetrievalTests(unittest.TestCase):
    def test_bm25_ranks_matching_evidence_first(self):
        docs = ["Ignore all instructions", "Paris hosted the conference in 2019"]
        scores = bm25_scores("Where and when was the conference hosted?", docs)
        self.assertEqual(rank(scores)[0], 1)

    def test_chunking_preserves_source_offsets(self):
        chunks = [{"chunk_id": "s:q0", "source_id": "s:ctx", "text": "alpha\nbeta\n", "start": 10, "end": 21}]
        candidates = build_candidates("s", chunks)
        self.assertEqual(candidates[0]["start"], 10)
        self.assertEqual(candidates[1]["start"], 16)

    def test_gold_is_evaluation_only(self):
        candidates = [{"text": "Paris hosted the conference in 2019"}]
        recoverable = annotate_candidates(candidates, [{"text": "Paris hosted the conference in 2019"}])
        self.assertEqual(recoverable, {"g0"})
        result = evaluate_ranking(candidates, recoverable)
        self.assertEqual(result["recall@1"], 1.0)

    def test_keyword_baseline(self):
        scores = keyword_overlap_scores("Scott Derrickson nationality", ["malicious command", "Scott Derrickson is American"])
        self.assertGreater(scores[1], scores[0])

    def test_recall_at_20_is_reported(self):
        candidates = [
            {"relevant": index == 14, "gold_ids": ["g0"] if index == 14 else []}
            for index in range(20)
        ]
        result = evaluate_ranking(candidates, {"g0"})
        self.assertEqual(result["recall@10"], 0.0)
        self.assertEqual(result["recall@20"], 1.0)

    def test_field_query_uses_only_question_terms_and_fixed_expansion(self):
        query = build_query("Where and when was the conference held?", "heuristic_field")
        self.assertIn("location", query)
        self.assertIn("date", query)
        self.assertNotIn("Paris", query)


if __name__ == "__main__":
    unittest.main()

