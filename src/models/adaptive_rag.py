import logging
from typing import List, Optional

from .generator import TextGenerator, build_prompt
from scoring.adaptive_confidence import AdaptiveConfidenceScorer
from .no_rag import NoRAGModel

logger = logging.getLogger(__name__)


class AdaptiveRAGModel:
    def __init__(
        self,
        retriever,
        model_name: str = "google/flan-t5-small",
        rerank_model: str = "all-MiniLM-L6-v2",
        device: int = -1,
    ):
        self.retriever = retriever
        self.generator = TextGenerator(model_name=model_name, device=device)
        self.preliminary = NoRAGModel(model_name=model_name, device=device)
        self.scorer = AdaptiveConfidenceScorer(rerank_model=rerank_model)

    def generate(self, query: str, task: str, top_k: int = 6, min_confidence: float = 0.2) -> str:
        preliminary_answer = self.preliminary.generate(query=query, task=task)
        retrieved = self.retriever.retrieve(query, top_k=top_k)
        scored = self.scorer.score_documents(query=query, preliminary_answer=preliminary_answer, docs=retrieved, task=task)
        filtered = [doc for doc in scored if doc.get("confidence", 0.0) >= 0.2]
        filtered = sorted(filtered, key=lambda item: item.get("confidence", 0.0), reverse=True)
        filtered = filtered[:2]  # limit to top 2 docs
        if len(filtered) == 0:
            filtered = retrieved[:2]
        self.last_docs_used = len(filtered)
        self.last_filter_rate = (len(retrieved) - self.last_docs_used) / len(retrieved) if retrieved else 0.0
        for doc in filtered:
            logger.info(
                "[Adaptive-RAG] doc=%s confidence=%.3f retrieval=%.3f semantic=%.3f usefulness=%.3f redundancy=%.3f length_penalty=%.3f",
                doc.get("id"),
                doc.get("confidence", 0.0),
                doc.get("retrieval_score", 0.0),
                doc.get("semantic_score", 0.0),
                doc.get("usefulness_score", 0.0),
                doc.get("redundancy_score", 0.0),
                doc.get("length_penalty", 0.0),
            )
        prompt = build_prompt(query=query, task=task, retrieved_docs=filtered, preliminary_answer=preliminary_answer)
        return self.generator.generate(prompt)
