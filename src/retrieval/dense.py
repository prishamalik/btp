import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from typing import Dict, Iterable, List


class DenseRetriever:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self.documents: List[Dict] = []
        self.embeddings = None

    def fit(self, documents: Iterable[Dict]) -> None:
        self.documents = [doc for doc in documents]
        texts = [str(doc.get("text", "")) for doc in self.documents]
        if texts:
            self.embeddings = self.model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
        else:
            self.embeddings = np.array([])

    def retrieve(self, query: str, top_k: int = 3) -> List[Dict]:
        if self.embeddings is None or not len(self.documents):
            return []
        query_embedding = self.model.encode([query], convert_to_numpy=True, normalize_embeddings=True)
        scores = cosine_similarity(query_embedding, self.embeddings)[0]
        best = np.argsort(scores)[::-1][:top_k]
        results = []
        for index in best:
            if scores[index] <= 0:
                continue
            doc = self.documents[index].copy()
            doc["score"] = float(scores[index])
            results.append(doc)
        return results
