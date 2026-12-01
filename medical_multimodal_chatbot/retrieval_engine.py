"""Reproducible retrieval engine for five medical-RAG research baselines.

Strategies:
  dense          Chroma vector retrieval
  bm25           BM25 sparse retrieval
  hybrid         weighted fusion of normalized Dense and BM25 scores
  rrf            reciprocal-rank fusion of Dense and BM25 rankings
  hybrid_rerank  weighted-hybrid candidate retrieval followed by CrossEncoder

This module is used by research scripts only. The production app remains unchanged.
"""
from __future__ import annotations

import re
from typing import Any

from rank_bm25 import BM25Okapi

STRATEGIES = ("dense", "bm25", "hybrid", "rrf", "hybrid_rerank")


def tokenize(text: str) -> list[str]:
    return re.findall(r"\\b\\w+\\b", (text or "").lower())


def minmax(values: list[float]) -> list[float]:
    if not values:
        return []
    lo, hi = min(values), max(values)
    if hi == lo:
        return [1.0] * len(values)
    return [(value - lo) / (hi - lo) for value in values]


class RetrievalEngine:
    """Five-method retrieval engine over a fixed Chroma collection."""

    def __init__(
        self,
        collection,
        embedding_model_name: str = "all-MiniLM-L6-v2",
        reranker_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        semantic_weight: float = 0.6,
        bm25_weight: float = 0.4,
        rrf_k: int = 60,
        candidate_multiplier: int = 4,
    ):
        if not 0 <= semantic_weight <= 1 or not 0 <= bm25_weight <= 1:
            raise ValueError("Fusion weights must be between 0 and 1.")
        if abs(semantic_weight + bm25_weight - 1.0) > 1e-8:
            raise ValueError("semantic_weight and bm25_weight must sum to 1.")
        if rrf_k < 1 or candidate_multiplier < 1:
            raise ValueError("rrf_k and candidate_multiplier must be positive.")

        self.collection = collection
        self.embedding_model_name = embedding_model_name
        self.semantic_weight = semantic_weight
        self.bm25_weight = bm25_weight
        self.rrf_k = rrf_k
        self.candidate_multiplier = candidate_multiplier

        data = collection.get(include=["documents", "metadatas"])
        self.ids = data["ids"]
        self.documents = data["documents"] or []
        self.metadatas = data["metadatas"] or [{} for _ in self.ids]
        if not self.ids:
            raise ValueError("Empty Chroma collection; run ingest.py first.")
        if len(self.ids) != len(self.documents):
            raise ValueError("Chroma returned inconsistent IDs and documents.")

        # Load the encoder once and reuse it for all Dense-based methods.
        from sentence_transformers import SentenceTransformer
        self.encoder = SentenceTransformer(embedding_model_name)
        self.bm25_index = BM25Okapi([tokenize(doc or "") for doc in self.documents])
        self.reranker_name = reranker_name
        self._reranker = None

    def _row(self, index: int, score: float, **extra) -> dict[str, Any]:
        return {
            "id": self.ids[index],
            "document": self.documents[index],
            "metadata": self.metadatas[index] or {},
            "score": float(score),
            **extra,
        }

    def _dense(self, query: str, k: int) -> list[dict[str, Any]]:
        query_vector = self.encoder.encode(query, normalize_embeddings=False).tolist()
        result = self.collection.query(
            query_embeddings=[query_vector],
            n_results=min(k, len(self.ids)),
            include=["documents", "metadatas", "distances"],
        )
        rows = []
        for position, chunk_id in enumerate(result["ids"][0]):
            distance = float(result["distances"][0][position])
            # Chroma's default squared-L2 distance is lower-is-better.
            rows.append({
                "id": chunk_id,
                "document": result["documents"][0][position],
                "metadata": result["metadatas"][0][position] or {},
                "score": 1.0 / (1.0 + max(distance, 0.0)),
                "distance": distance,
            })
        return rows

    def _bm25(self, query: str, k: int) -> list[dict[str, Any]]:
        raw_scores = self.bm25_index.get_scores(tokenize(query)).tolist()
        indices = sorted(range(len(raw_scores)), key=lambda i: raw_scores[i], reverse=True)[:min(k, len(self.ids))]
        normalized = minmax([float(raw_scores[i]) for i in indices])
        return [self._row(i, normalized[pos], bm25_raw_score=float(raw_scores[i]))
                for pos, i in enumerate(indices)]

    def _candidate_count(self, top_k: int) -> int:
        return min(max(top_k * self.candidate_multiplier, top_k), len(self.ids))

    def _candidate_union(self, query: str, count: int) -> dict[str, dict[str, Any]]:
        candidates: dict[str, dict[str, Any]] = {}
        dense_rows = self._dense(query, count)
        bm25_rows = self._bm25(query, count)
        for row in dense_rows:
            candidates[row["id"]] = {**row, "dense_score": row["score"], "bm25_score": 0.0}
        for row in bm25_rows:
            if row["id"] not in candidates:
                candidates[row["id"]] = {**row, "dense_score": 0.0, "bm25_score": row["score"]}
            else:
                candidates[row["id"]]["bm25_score"] = row["score"]
        return candidates

    def _hybrid(self, query: str, k: int) -> list[dict[str, Any]]:
        count = self._candidate_count(k)
        candidates = self._candidate_union(query, count)
        for row in candidates.values():
            row["score"] = (
                self.semantic_weight * row["dense_score"]
                + self.bm25_weight * row["bm25_score"]
            )
        return sorted(candidates.values(), key=lambda x: x["score"], reverse=True)[:k]

    def _rrf(self, query: str, k: int) -> list[dict[str, Any]]:
        count = self._candidate_count(k)
        dense_rows = self._dense(query, count)
        bm25_rows = self._bm25(query, count)
        scores: dict[str, float] = {}
        rank_details: dict[str, dict[str, int | None]] = {}
        for name, rows in (("dense_rank", dense_rows), ("bm25_rank", bm25_rows)):
            for rank, row in enumerate(rows, start=1):
                chunk_id = row["id"]
                scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (self.rrf_k + rank)
                rank_details.setdefault(chunk_id, {"dense_rank": None, "bm25_rank": None})[name] = rank
        by_id = {row["id"]: row for row in dense_rows + bm25_rows}
        ordered = sorted(scores, key=scores.get, reverse=True)[:k]
        return [{**by_id[chunk_id], "score": scores[chunk_id], **rank_details[chunk_id]}
                for chunk_id in ordered]

    def _hybrid_rerank(self, query: str, k: int) -> list[dict[str, Any]]:
        # Use the same weighted-hybrid candidate-generation stage on every query.
        candidates = self._hybrid(query, self._candidate_count(k))
        if self._reranker is None:
            from sentence_transformers import CrossEncoder
            self._reranker = CrossEncoder(self.reranker_name)
        scores = self._reranker.predict(
            [[query, row["document"]] for row in candidates],
            show_progress_bar=False,
        )
        ranked = [{**row, "reranker_score": float(score)} for row, score in zip(candidates, scores)]
        return sorted(ranked, key=lambda x: x["reranker_score"], reverse=True)[:k]

    def search(self, query: str, strategy: str = "hybrid", top_k: int = 5) -> list[dict[str, Any]]:
        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")
        if top_k < 1:
            raise ValueError("top_k must be positive.")
        if strategy == "dense":
            return self._dense(query, top_k)
        if strategy == "bm25":
            return self._bm25(query, top_k)
        if strategy == "hybrid":
            return self._hybrid(query, top_k)
        if strategy == "rrf":
            return self._rrf(query, top_k)
        if strategy == "hybrid_rerank":
            return self._hybrid_rerank(query, top_k)
        raise ValueError(f"Unknown strategy {strategy!r}. Choose from {STRATEGIES}.")
