import math
import re
from collections import Counter
from typing import Dict, Iterable, List

from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer


def normalize_score(value: float, max_value: float = 1.0) -> float:
    if max_value == 0:
        return 0.0
    return max(0.0, min(1.0, value / max_value))


def _tokenize(text: str) -> List[str]:
    return [token for token in re.findall(r"\w+", text.lower()) if token]


def exact_overlap(a: str, b: str) -> float:
    tokens_a = set(_tokenize(a))
    tokens_b = set(_tokenize(b))
    if not tokens_a or not tokens_b:
        return 0.0
    overlap = tokens_a.intersection(tokens_b)
    return len(overlap) / max(len(tokens_a), len(tokens_b))


def _length_penalty(text: str, max_tokens: int = 500) -> float:
    tokens = _tokenize(text)
    if not tokens:
        return 0.0
    ratio = len(tokens) / max_tokens
    return min(1.0, ratio)


def _redundancy_penalty(doc: Dict, docs: Iterable[Dict], encoder: SentenceTransformer) -> float:
    if not docs:
        return 0.0
    doc_text = str(doc.get("text", ""))
    other_texts = [str(other.get("text", "")) for other in docs if other.get("id") != doc.get("id")]
    if not other_texts:
        return 0.0
    embedding = encoder.encode([doc_text], convert_to_numpy=True, normalize_embeddings=True)
    others = encoder.encode(other_texts, convert_to_numpy=True, normalize_embeddings=True)
    similarities = cosine_similarity(embedding, others)[0]
    return float(min(1.0, max(similarities)))


def compute_confidence(
    doc: Dict,
    retrieval_score: float,
    semantic_score: float,
    usefulness_score: float,
    redundancy_score: float,
    length_penalty: float,
    weights: Dict[str, float],
) -> float:
    r = normalize_score(retrieval_score)
    s = normalize_score(semantic_score)
    u = normalize_score(usefulness_score)
    d = normalize_score(redundancy_score)
    l = normalize_score(length_penalty)
    confidence = (
        0.5 * r +
        0.3 * s +
        0.1 * u -
        0.05 * d -
        0.05 * l
    )
    return max(0.0, min(1.0, confidence))


def compute_usefulness(task: str, query: str, preliminary_answer: str, doc_text: str) -> float:
    score = exact_overlap(preliminary_answer, doc_text) * 0.5 + exact_overlap(query, doc_text) * 0.5
    if task == "sentiment":
        sentiment_terms = ["good", "bad", "love", "hate", "excellent", "poor", "recommend", "terrible"]
        doc_lower = doc_text.lower()
        matches = sum(1 for token in sentiment_terms if token in doc_lower)
        score += matches / len(sentiment_terms)
    return min(1.0, score)


def semantic_similarity(encoder: SentenceTransformer, text_a: str, text_b: str) -> float:
    if not text_a or not text_b:
        return 0.0
    embeddings = encoder.encode([text_a, text_b], convert_to_numpy=True, normalize_embeddings=True)
    similarity = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]
    return float(max(0.0, min(1.0, similarity)))
