import math
import re
from typing import Dict, Iterable, List, Optional


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.replace("\n", " ").replace("\r", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def tokenize_text(text: str) -> List[str]:
    return [token for token in re.findall(r"\w+|[^\s]", text.lower()) if token.strip()]


def chunk_text(text: str, chunk_size: int = 300, overlap: int = 50) -> List[str]:
    tokens = tokenize_text(clean_text(text))
    if not tokens:
        return []
    chunks = []
    step = max(chunk_size - overlap, 1)
    for start in range(0, len(tokens), step):
        end = start + chunk_size
        chunk_tokens = tokens[start:end]
        if chunk_tokens:
            chunks.append(" ".join(chunk_tokens))
        if end >= len(tokens):
            break
    return chunks


def chunk_dataset(
    dataset: Iterable[Dict],
    task: str,
    chunk_size: int = 300,
    overlap: int = 50,
) -> List[Dict[str, object]]:
    chunks = []
    for item_index, item in enumerate(dataset):
        context = item.get("context", "")
        if isinstance(context, list):
            raw_docs = [clean_text(str(entry)) for entry in context]
        else:
            raw_docs = [clean_text(str(context))]
        for doc_index, raw_doc in enumerate(raw_docs):
            for part_index, chunk in enumerate(chunk_text(raw_doc, chunk_size, overlap)):
                chunks.append(
                    {
                        "id": f"{task}_{item_index}_{doc_index}_{part_index}",
                        "task": task,
                        "text": chunk,
                        "metadata": {
                            "source_item": item_index,
                            "doc_index": doc_index,
                            "task": task,
                        },
                    }
                )
    return chunks


def normalize_dataset(dataset: Iterable[Dict]) -> List[Dict[str, str]]:
    normalized = []
    for item in dataset:
        normalized.append(
            {
                "query": clean_text(str(item.get("query", ""))),
                "context": item.get("context"),
                "answer": clean_text(str(item.get("answer", ""))),
            }
        )
    return normalized
