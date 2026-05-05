from typing import List

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from .generator import TextGenerator, build_prompt


class RerankRAGModel:
    def __init__(self, retriever, model_name: str = "google/flan-t5-small", rerank_model: str = "all-MiniLM-L6-v2", device: int = -1):
        self.retriever = retriever
        self.generator = TextGenerator(model_name=model_name, device=device)
        self.rerank_encoder = SentenceTransformer(rerank_model)

    def _rerank(self, query: str, docs: List[dict], top_n: int) -> List[dict]:
        if not docs:
            return []
        query_embedding = self.rerank_encoder.encode([query], convert_to_numpy=True, normalize_embeddings=True)
        doc_texts = [doc.get("text", "") for doc in docs]
        doc_embeddings = self.rerank_encoder.encode(doc_texts, convert_to_numpy=True, normalize_embeddings=True)
        scores = cosine_similarity(query_embedding, doc_embeddings)[0]
        ranked = sorted(
            [{**doc, "rerank_score": float(scores[idx])} for idx, doc in enumerate(docs)],
            key=lambda item: item["rerank_score"],
            reverse=True,
        )
        return ranked[:top_n]

    def generate(self, query: str, task: str, top_k: int = 6, top_n: int = 3) -> str:
        retrieved = self.retriever.retrieve(query, top_k=top_k)
        reranked = self._rerank(query=query, docs=retrieved, top_n=top_n)
        prompt = build_prompt(query=query, task=task, retrieved_docs=reranked)
        return self.generator.generate(prompt)
