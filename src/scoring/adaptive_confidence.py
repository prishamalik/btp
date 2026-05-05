from typing import Dict, Iterable, List

from sentence_transformers import SentenceTransformer

from .base_confidence import (
    compute_confidence,
    compute_usefulness,
    semantic_similarity,
    _length_penalty,
    _redundancy_penalty,
)


class AdaptiveConfidenceScorer:
    def __init__(self, rerank_model: str = "all-MiniLM-L6-v2"):
        self.encoder = SentenceTransformer(rerank_model)

    def _task_weights(self, task: str) -> Dict[str, float]:
        base_weights = {
            "alpha": 1.0,
            "beta": 1.0,
            "gamma": 1.0,
            "delta": 0.5,
            "epsilon": 0.2,
        }
        if task == "qa":
            base_weights.update({"alpha": 1.4, "beta": 1.3, "gamma": 1.0, "delta": 0.5, "epsilon": 0.2})
        elif task == "sentiment":
            base_weights.update({"alpha": 1.0, "beta": 0.9, "gamma": 1.5, "delta": 0.4, "epsilon": 0.2})
        elif task == "summarization":
            base_weights.update({"alpha": 1.0, "beta": 1.1, "gamma": 1.0, "delta": 0.8, "epsilon": 0.25})
        return base_weights

    def score_documents(
        self,
        query: str,
        preliminary_answer: str,
        docs: Iterable[Dict],
        task: str,
    ) -> List[Dict]:
        scored_documents = []
        docs = list(docs)
        for doc in docs:
            retrieval_score = float(doc.get("score", 0.0))
            semantic_score = semantic_similarity(self.encoder, query, doc.get("text", ""))
            usefulness_score = compute_usefulness(task, query, preliminary_answer, doc.get("text", ""))
            redundancy_score = _redundancy_penalty(doc, docs, self.encoder)
            length_penalty = _length_penalty(str(doc.get("text", "")))
            confidence = compute_confidence(
                doc,
                retrieval_score=retrieval_score,
                semantic_score=semantic_score,
                usefulness_score=usefulness_score,
                redundancy_score=redundancy_score,
                length_penalty=length_penalty,
                weights={},
            )
            enriched = doc.copy()
            enriched["confidence"] = confidence
            enriched["retrieval_score"] = retrieval_score
            enriched["semantic_score"] = semantic_score
            enriched["usefulness_score"] = usefulness_score
            enriched["redundancy_score"] = redundancy_score
            enriched["length_penalty"] = length_penalty
            scored_documents.append(enriched)
        return scored_documents
