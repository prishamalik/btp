from typing import Dict, Iterable, List

from .bm25 import BM25Retriever
from .dense import DenseRetriever


class HybridRetriever:
    def __init__(self, bm25_weight: float = 0.5, dense_weight: float = 0.5, dense_model_name: str = "all-MiniLM-L6-v2"):
        self.bm25 = BM25Retriever()
        self.dense = DenseRetriever(model_name=dense_model_name)
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight

    def fit(self, documents: Iterable[Dict]) -> None:
        self.bm25.fit(documents)
        self.dense.fit(documents)

    @staticmethod
    def _normalize_scores(scores):
        if not scores:
            return scores
        min_score = min(scores)
        max_score = max(scores)
        if max_score == min_score:
            return [1.0 for _ in scores]
        return [(score - min_score) / (max_score - min_score) for score in scores]

    def retrieve(self, query: str, top_k: int = 3) -> List[Dict]:
        bm25_docs = self.bm25.retrieve(query, top_k=top_k * 2)
        dense_docs = self.dense.retrieve(query, top_k=top_k * 2)
        bm25_scores = [doc["score"] for doc in bm25_docs]
        dense_scores = [doc["score"] for doc in dense_docs]
        normalized_bm25 = self._normalize_scores(bm25_scores)
        normalized_dense = self._normalize_scores(dense_scores)
        score_map = {}
        for doc, score in zip(bm25_docs, normalized_bm25):
            doc_id = doc.get("id")
            score_map[doc_id] = score_map.get(doc_id, 0.0) + score * self.bm25_weight
            score_map[doc_id] = max(score_map[doc_id], 0.0)
            score_map[doc_id] += 0.0
            score_map[f"{doc_id}_data"] = doc
        for doc, score in zip(dense_docs, normalized_dense):
            doc_id = doc.get("id")
            score_map[doc_id] = score_map.get(doc_id, 0.0) + score * self.dense_weight
            score_map[f"{doc_id}_data"] = doc
        combined = []
        for doc_id, combined_score in score_map.items():
            if doc_id.endswith("_data"):
                continue
            doc = score_map.get(f"{doc_id}_data")
            if doc is None:
                continue
            enriched = doc.copy()
            enriched["score"] = float(combined_score)
            combined.append(enriched)
        combined.sort(key=lambda item: item["score"], reverse=True)
        return combined[:top_k]
