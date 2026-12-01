"""Unit tests for retrieval fusion logic without downloading models or Chroma."""
import unittest

from rank_bm25 import BM25Okapi
from retrieval_engine import RetrievalEngine, tokenize


class FakeEncoder:
    def encode(self, text, **kwargs):
        return [1.0, 0.0]


class FakeCollection:
    def __init__(self):
        self.ids = ["a", "b", "c", "d"]
        self.documents = ["alpha text", "beta text", "gamma text", "delta text"]
        self.metadatas = [{"source": "test"} for _ in self.ids]

    def get(self, include=None):
        return {"ids": self.ids, "documents": self.documents, "metadatas": self.metadatas}

    def query(self, query_embeddings, n_results, include):
        ids = self.ids[:n_results]
        return {
            "ids": [ids],
            "documents": [[self.documents[self.ids.index(x)] for x in ids]],
            "metadatas": [[self.metadatas[self.ids.index(x)] for x in ids]],
            "distances": [[float(i) for i, _ in enumerate(ids)]],
        }


class RetrievalFusionTests(unittest.TestCase):
    def setUp(self):
        self.engine = RetrievalEngine.__new__(RetrievalEngine)
        self.engine.encoder = FakeEncoder()
        self.engine.collection = FakeCollection()
        self.engine.ids = self.engine.collection.ids
        self.engine.documents = self.engine.collection.documents
        self.engine.metadatas = self.engine.collection.metadatas
        self.engine.semantic_weight = 0.6
        self.engine.bm25_weight = 0.4
        self.engine.rrf_k = 60
        self.engine.candidate_multiplier = 4
        self.engine._reranker = None
        self.engine.reranker_name = "unused"
        self.engine.bm25_index = BM25Okapi([tokenize(x) for x in self.engine.documents])

    def test_rrf_returns_unique_ids(self):
        rows = self.engine._rrf("alpha", 3)
        self.assertEqual(len(rows), 3)
        self.assertEqual(len({row["id"] for row in rows}), 3)

    def test_rrf_scores_are_positive(self):
        rows = self.engine._rrf("alpha", 3)
        self.assertTrue(all(row["score"] > 0 for row in rows))

    def test_hybrid_returns_at_most_top_k(self):
        rows = self.engine._hybrid("alpha", 2)
        self.assertLessEqual(len(rows), 2)

    def test_strategy_list_has_five_methods(self):
        from retrieval_engine import STRATEGIES
        self.assertEqual(len(STRATEGIES), 5)
        self.assertIn("rrf", STRATEGIES)


if __name__ == "__main__":
    unittest.main()
