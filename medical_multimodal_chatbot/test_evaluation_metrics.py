"""Tests for retrieval metric calculations; import is intentionally lightweight."""
import math
import unittest
from evaluate_retrieval import metrics

class RankingMetricsTests(unittest.TestCase):
    def test_perfect_ranking(self):
        result=metrics(["a","b","c"],["a","b"],3)
        self.assertAlmostEqual(result["precision_at_k"],2/3)
        self.assertAlmostEqual(result["recall_at_k"],1.0)
        self.assertAlmostEqual(result["mrr"],1.0)
        self.assertAlmostEqual(result["ndcg_at_k"],1.0)

    def test_relevant_item_at_rank_two(self):
        result=metrics(["x","a"],["a"],2)
        self.assertAlmostEqual(result["mrr"],0.5)
        self.assertAlmostEqual(result["recall_at_k"],1.0)

    def test_duplicate_retrieval_does_not_inflate(self):
        result=metrics(["a","a","b"],["a"],3)
        self.assertAlmostEqual(result["precision_at_k"],1/3)

if __name__=="__main__":
    unittest.main()
