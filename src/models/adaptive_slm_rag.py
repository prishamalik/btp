import logging
from pathlib import Path

from .confidence_model import ConfidencePredictor
from .generator import TextGenerator, build_prompt

logger = logging.getLogger(__name__)


class AdaptiveSLMRAGModel:
    def __init__(
        self,
        retriever,
        model_name: str = "google/flan-t5-small",
        confidence_model_name: str = "all-MiniLM-L6-v2",
        confidence_checkpoint: str | Path | None = None,
        device: int = -1,
    ):
        self.retriever = retriever
        self.generator = TextGenerator(model_name=model_name, device=device)
        checkpoint_path = (
            Path(confidence_checkpoint).resolve()
            if confidence_checkpoint
            else Path(__file__).resolve().parents[1] / "confidence_model.pt"
        )
        try:
            self.confidence_predictor = ConfidencePredictor(
                model_name=confidence_model_name,
                device=device if device >= 0 else None,
                checkpoint_path=checkpoint_path,
            )
        except FileNotFoundError:
            logger.warning(
                "Adaptive-SLM-RAG confidence checkpoint not found at %s. Using untrained predictor.",
                checkpoint_path,
            )
            self.confidence_predictor = ConfidencePredictor(
                model_name=confidence_model_name,
                device=device if device >= 0 else None,
                checkpoint_path=None,
            )
        self.last_docs_used = 0
        self.last_filter_rate = 0.0

    def generate(self, query: str, task: str, top_k: int = 3) -> str:
        retrieved = self.retriever.retrieve(query, top_k=top_k)
        scored_docs = []
        for doc in retrieved:
            score = self.confidence_predictor.predict(query=query, document=str(doc.get("text", "")))
            scored_docs.append({**doc, "confidence": float(score)})
        filtered = [doc for doc in scored_docs if doc.get("confidence", 0.0) > 0.3]
        if not filtered:
            filtered = scored_docs[:1]
        filtered = sorted(filtered, key=lambda item: item.get("confidence", 0.0), reverse=True)
        self.last_docs_used = len(filtered)
        self.last_filter_rate = (len(retrieved) - self.last_docs_used) / len(retrieved) if retrieved else 0.0
        for doc in filtered:
            logger.info(
                "[Adaptive-SLM-RAG] doc=%s confidence=%.3f",
                doc.get("id"),
                doc.get("confidence", 0.0),
            )
        prompt = build_prompt(query=query, task=task, retrieved_docs=filtered)
        return self.generator.generate(prompt)
