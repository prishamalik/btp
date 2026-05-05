import math
import re
from collections import Counter, defaultdict
from typing import Dict, Iterable, List


class BM25Retriever:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.documents: List[Dict] = []
        self.doc_freq: Dict[str, int] = defaultdict(int)
        self.doc_len: List[int] = []
        self.avg_doc_len: float = 0.0
        self.total_docs: int = 0

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return [token for token in re.findall(r"\w+", text.lower()) if token]

    def fit(self, documents: Iterable[Dict]) -> None:
        self.documents = []
        self.doc_freq = defaultdict(int)
        self.doc_len = []
        for doc in documents:
            text = str(doc.get("text", ""))
            tokens = self._tokenize(text)
            self.doc_len.append(len(tokens))
            frequencies = set(tokens)
            for token in frequencies:
                self.doc_freq[token] += 1
            self.documents.append({"text": text, "metadata": doc.get("metadata", {}), "original": doc})
        self.total_docs = len(self.documents)
        self.avg_doc_len = float(sum(self.doc_len) / self.total_docs) if self.total_docs else 0.0

    def _idf(self, term: str) -> float:
        df = self.doc_freq.get(term, 0)
        if df == 0:
            return 0.0
        return math.log(1 + (self.total_docs - df + 0.5) / (df + 0.5))

    def _score(self, query_tokens: List[str], index: int) -> float:
        doc = self.documents[index]
        doc_tokens = self._tokenize(doc["text"])
        doc_len = len(doc_tokens)
        term_freq = Counter(doc_tokens)
        score = 0.0
        for token in query_tokens:
            if term_freq[token] == 0:
                continue
            idf = self._idf(token)
            numerator = term_freq[token] * (self.k1 + 1)
            denominator = term_freq[token] + self.k1 * (1 - self.b + self.b * doc_len / self.avg_doc_len)
            score += idf * numerator / denominator
        return score

    def retrieve(self, query: str, top_k: int = 3) -> List[Dict]:
        if not self.documents:
            return []
        query_tokens = self._tokenize(query)
        scored = []
        for idx in range(len(self.documents)):
            score = self._score(query_tokens, idx)
            if score > 0:
                scored.append((score, self.documents[idx]["original"]))
        scored.sort(key=lambda x: x[0], reverse=True)
        results = []
        for score, original in scored[:top_k]:
            doc = original.copy()
            doc["score"] = score
            results.append(doc)
        return results
