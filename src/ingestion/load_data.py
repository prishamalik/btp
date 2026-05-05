import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional


def _read_json_file(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if isinstance(data, dict):
        return [data]
    return data


def _load_first_available_file(directory: Path, pattern: str) -> List[Dict[str, Any]]:
    if not directory.exists() or not directory.is_dir():
        return []
    for entry in sorted(directory.iterdir()):
        if entry.is_file() and entry.name.endswith(pattern):
            return _read_json_file(entry)
    return []


def _normalize_record(record: Dict[str, Any], task: str) -> Dict[str, Any]:
    query = str(record.get("query", "")).strip()
    context = record.get("context", "")
    answer = str(record.get("answer", "")).strip()
    if task == "sentiment" and not query:
        query = str(record.get("review", "")).strip()
    return {"query": query, "context": context, "answer": answer}


def load_qa_dataset(path: Optional[str] = None) -> List[Dict[str, Any]]:
    directory = Path(path or Path(__file__).resolve().parents[2] / "data" / "qa_dataset")
    records = _load_first_available_file(directory, ".json")
    if not records:
        records = [
            {
                "query": "What is the capital of France?",
                "context": "France is a country in Western Europe. Paris is its capital and largest city, known for the Eiffel Tower.",
                "answer": "Paris",
            }
        ]
    return [_normalize_record(record, "qa") for record in records]


def load_sentiment_dataset(path: Optional[str] = None) -> List[Dict[str, Any]]:
    directory = Path(path or Path(__file__).resolve().parents[2] / "data" / "sentiment_dataset")
    records = _load_first_available_file(directory, ".json")
    if not records:
        records = [
            {
                "query": "The movie had beautiful cinematography but the plot was slow and predictable.",
                "context": "A customer review describing a recent film.",
                "answer": "negative",
            }
        ]
    return [_normalize_record(record, "sentiment") for record in records]


def load_summarization_dataset(path: Optional[str] = None) -> List[Dict[str, Any]]:
    directory = Path(path or Path(__file__).resolve().parents[2] / "data" / "summarization_dataset")
    records = _load_first_available_file(directory, ".json")
    if not records:
        records = [
            {
                "query": "Summarize the article below.",
                "context": "A city council approved a new sustainability initiative to reduce emissions by expanding transit and green building codes.",
                "answer": "The city council approved a sustainability plan to reduce emissions with transit and green building measures.",
            }
        ]
    return [_normalize_record(record, "summarization") for record in records]
