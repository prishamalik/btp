import json
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root / "src"))

from ingestion.load_data import (
    load_qa_dataset,
    load_sentiment_dataset,
    load_summarization_dataset,
)
from preprocessing.chunking import clean_text, normalize_dataset, chunk_dataset
from retrieval.hybrid import HybridRetriever


def build_confidence_training_set() -> None:
    training_examples = []
    for task_name, loader in [
        ("qa", load_qa_dataset),
        ("sentiment", load_sentiment_dataset),
        ("summarization", load_summarization_dataset),
    ]:
        dataset = loader()
        normalized = normalize_dataset(dataset)
        chunks = chunk_dataset(normalized, task=task_name, chunk_size=300, overlap=60)
        retriever = HybridRetriever()
        retriever.fit(chunks)

        for item in normalized:
            query = clean_text(str(item.get("query", "")))
            answer = clean_text(str(item.get("answer", "")))
            retrieved = retriever.retrieve(query, top_k=3)
            for doc in retrieved:
                document_text = clean_text(str(doc.get("text", "")))
                label = 1 if answer.lower() and answer.lower() in document_text.lower() else 0
                training_examples.append(
                    {
                        "query": query,
                        "document": document_text,
                        "task": task_name,
                        "label": label,
                    }
                )

    output_path = project_root / "data" / "confidence_training.json"
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(training_examples, handle, indent=2)
    print(f"Saved confidence training dataset to {output_path}")


if __name__ == "__main__":
    build_confidence_training_set()
