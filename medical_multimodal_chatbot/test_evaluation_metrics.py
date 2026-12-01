"""Unit tests for the dependency-free ranking metric helper."""
import unittest
from evaluate_retrieval import ranking_metrics as metrics

class RankingMetricsTests(unittest.TestCase):
    def test_perfect_ranking(self):
        result=metrics(["a","b","c"],["a","b"],3)
        self.assertAlmostEqual(result["precision_at_k"],2/3)
        self.assertAlmostEqual(result["recall_at_k"],1.0)
        self.assertAlmostEqual(result["mrr"],1.0)
        self.assertAlmostEqual(result["ndcg_at_k"],1.0)
    def test_rank_two(self):
        result=metrics(["x","a"],["a"],2)
        self.assertAlmostEqual(result["mrr"],0.5)
        self.assertAlmostEqual(result["recall_at_k"],1.0)
    def test_duplicates(self):
        result=metrics(["a","a","b"],["a"],3)
        self.assertAlmostEqual(result["precision_at_k"],1/3)
    def test_empty_retrieval(self):
        result=metrics([],["a"],5)
        self.assertEqual(result["precision_at_k"],0.0)
        self.assertEqual(result["mrr"],0.0)
    def test_no_labels(self):
        result=metrics(["a"],[],5)
        self.assertTrue(str(result["recall_at_k"])=="nan")

if __name__=="__main__": unittest.main()
