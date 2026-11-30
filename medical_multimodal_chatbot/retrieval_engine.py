"""Lazy reusable retrieval engine for research experiments."""
from __future__ import annotations
import re
from typing import Any
from rank_bm25 import BM25Okapi


def tokenize(text: str) -> list[str]:
    return re.findall(r"\b\w+\b", text.lower())

def minmax(values: list[float]) -> list[float]:
    if not values: return []
    lo, hi = min(values), max(values)
    if hi == lo: return [1.0] * len(values)
    return [(v-lo)/(hi-lo) for v in values]

class RetrievalEngine:
    """Supports dense, BM25, weighted hybrid, and hybrid+cross-encoder."""
    def __init__(self, collection, embedding_model_name="all-MiniLM-L6-v2",
                 reranker_name="cross-encoder/ms-marco-MiniLM-L-6-v2",
                 semantic_weight=0.6, bm25_weight=0.4):
        if abs(semantic_weight + bm25_weight - 1.0) > 1e-8:
            raise ValueError("semantic_weight and bm25_weight must sum to 1.")
        self.collection = collection
        self.embedding_model_name = embedding_model_name
        self.encoder = None
        self.semantic_weight, self.bm25_weight = semantic_weight, bm25_weight
        data = collection.get(include=["documents", "metadatas"])
        self.ids, self.documents = data["ids"], data["documents"] or []
        self.metadatas = data["metadatas"] or [{} for _ in self.ids]
        if not self.ids: raise ValueError("Empty Chroma collection; run ingest.py.")
        self.bm25 = BM25Okapi([tokenize(d or "") for d in self.documents])
        self.reranker_name, self._reranker = reranker_name, None

    def _dense(self, query, k):
        result = self.collection.query(query_embeddings=[self.encoder.encode(query).tolist()],
            n_results=min(k, len(self.ids)), include=["documents","metadatas","distances"])
        rows=[]
        for i, doc_id in enumerate(result["ids"][0]):
            distance=float(result["distances"][0][i])
            rows.append({"id":doc_id,"document":result["documents"][0][i],
                "metadata":result["metadatas"][0][i] or {},
                "score":1.0/(1.0+max(distance,0.0))})
        return rows

    def _bm25(self, query, k):
        scores=self.bm25.get_scores(tokenize(query)).tolist()
        indices=sorted(range(len(scores)),key=lambda i:scores[i],reverse=True)[:k]
        norm=minmax([float(scores[i]) for i in indices])
        return [{"id":self.ids[i],"document":self.documents[i],
            "metadata":self.metadatas[i] or {},"score":norm[pos]}
            for pos,i in enumerate(indices)]

    def _hybrid(self, query, k):
        n=min(max(k*3,10),len(self.ids)); candidates={}
        for item in self._dense(query,n):
            candidates[item["id"]]={**item,"dense_score":item["score"],"bm25_score":0.0}
        for item in self._bm25(query,n):
            if item["id"] not in candidates:
                candidates[item["id"]]={**item,"dense_score":0.0,"bm25_score":item["score"]}
            else: candidates[item["id"]]["bm25_score"]=item["score"]
        for item in candidates.values():
            item["score"]=self.semantic_weight*item["dense_score"]+self.bm25_weight*item["bm25_score"]
        return sorted(candidates.values(),key=lambda x:x["score"],reverse=True)[:k]

    def search(self, query: str, strategy="hybrid", top_k=5) -> list[dict[str,Any]]:
        if not query or not query.strip(): raise ValueError("Query cannot be empty.")
        if top_k<1: raise ValueError("top_k must be positive.")
        if strategy=="dense": return self._dense(query,top_k)
        if strategy=="bm25": return self._bm25(query,top_k)
        if strategy=="hybrid": return self._hybrid(query,top_k)
        if strategy=="hybrid_rerank":
            candidates=self._hybrid(query,min(max(top_k*3,10),len(self.ids)))
            if self._reranker is None:
                from sentence_transformers import CrossEncoder
                self._reranker=CrossEncoder(self.reranker_name)
            scores=self._reranker.predict([[query,x["document"]] for x in candidates])
            rows=[{**x,"reranker_score":float(s)} for x,s in zip(candidates,scores)]
            return sorted(rows,key=lambda x:x["reranker_score"],reverse=True)[:top_k]
        raise ValueError(f"Unknown strategy: {strategy}")
