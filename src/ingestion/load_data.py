import json
from pathlib import Path
from typing import Any, Dict, List, Optional


def _read_json_file(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if isinstance(data, dict):
        return [data]
    return data


def _normalize_record(record: Dict[str, Any], task: str) -> Dict[str, Any]:
    query = str(record.get("query", "")).strip()
    context = record.get("context", "")
    answer = str(record.get("answer", "")).strip()
    if task == "sentiment" and not query:
        query = str(record.get("review", "")).strip()
    return {"query": query, "context": context, "answer": answer}


def load_qa_dataset(path: Optional[str] = None) -> List[Dict[str, Any]]:
    file_path = Path(path or Path(__file__).resolve().parents[2] / "data" / "qa_dataset" / "qa_real.json")
    if file_path.exists():
        try:
            records = _read_json_file(file_path)
            return [_normalize_record(record, "qa") for record in records]
        except Exception:
            pass
    
    # Fallback to sample data
    records = [
        {
            "query": "What is the capital of France?",
            "context": "France is a country in Western Europe. Paris is its capital and largest city, known for the Eiffel Tower.",
            "answer": "Paris",
        }
    ]
    return [_normalize_record(record, "qa") for record in records]


def load_sentiment_dataset(path: Optional[str] = None) -> List[Dict[str, Any]]:
    file_path = Path(path or Path(__file__).resolve().parents[2] / "data" / "sentiment_dataset" / "sentiment_real.json")
    if file_path.exists():
        try:
            records = _read_json_file(file_path)
            return [_normalize_record(record, "sentiment") for record in records]
        except Exception:
            pass
    
    # Fallback to sample data
    records = [
        {
            "query": "The movie had beautiful cinematography but the plot was slow and predictable.",
            "context": "A customer review describing a recent film.",
            "answer": "negative",
        }
    ]
    return [_normalize_record(record, "sentiment") for record in records]


def load_summarization_dataset(path: Optional[str] = None) -> List[Dict[str, Any]]:
    file_path = Path(path or Path(__file__).resolve().parents[2] / "data" / "summarization_dataset" / "summarization_real.json")
    if file_path.exists():
        try:
            records = _read_json_file(file_path)
            return [_normalize_record(record, "summarization") for record in records]
        except Exception:
            pass
    
    # Fallback to sample data
    records = [
        {
            "query": "Summarize the article below.",
            "context": "A city council approved a new sustainability initiative to reduce emissions by expanding transit and green building codes.",
            "answer": "The city council approved a sustainability plan to reduce emissions with transit and green building measures.",
        }
    ]
    return [_normalize_record(record, "summarization") for record in records]
    
    # Fallback to local sample file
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
    print("[LOAD_SENT] Entering load_sentiment_dataset", flush=True)
    print("[LOAD_SENT] Checking cache...", flush=True)
    cache_path = Path(__file__).resolve().parents[2] / "data" / "sentiment_dataset" / "sentiment_real.json"
    
    # Try to load from cache
    if cache_path.exists():
        try:
            print("[LOAD_SENT] Found cache file, reading...", flush=True)
            records = _read_json_file(cache_path)
            print(f"[LOAD_SENT] Loaded sentiment dataset from cache: {len(records)} records", flush=True)
            result = [_normalize_record(record, "sentiment") for record in records]
            print(f"[LOAD_SENT] Returning {len(result)} normalized records", flush=True)
            return result
        except Exception as e:
            print(f"[LOAD_SENT] Warning: Failed to load cached sentiment dataset: {e}. Attempting to download...", flush=True)
    
    # Try to download from HuggingFace
    if HF_AVAILABLE:
        try:
            print("[LOAD_SENT] Downloading sentiment dataset from HuggingFace (limit: 10 for debugging)...", flush=True)
            dataset = load_dataset("stanfordnlp/sst2", split="validation")
            print("[LOAD_SENT] Dataset loaded, processing items...", flush=True)
            records = []
            for i, item in enumerate(dataset):
                if i >= 10:  # Reduced to 10 for debugging
                    print(f"[LOAD_SENT] Reached limit of 10, stopping", flush=True)
                    break
                records.append({
                    "query": item["sentence"],
                    "answer": "positive" if item["label"] == 1 else "negative",
                    "context": item["sentence"],
                })
            
            print(f"[LOAD_SENT] Processing complete: {len(records)} records", flush=True)
            # Cache the results
            print("[LOAD_SENT] Saving cache...", flush=True)
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with cache_path.open("w", encoding="utf-8") as handle:
                json.dump(records, handle, indent=2)
            print(f"[LOAD_SENT] Downloaded and cached sentiment dataset: {len(records)} records", flush=True)
            result = [_normalize_record(record, "sentiment") for record in records]
            print(f"[LOAD_SENT] Returning {len(result)} normalized records", flush=True)
            return result
        except Exception as e:
            print(f"[LOAD_SENT] Warning: Failed to download sentiment dataset from HuggingFace: {e}. Using fallback...", flush=True)
    
    # Fallback to local sample file
    print("[LOAD_SENT] Using fallback sample data", flush=True)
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
    print(f"[LOAD_SENT] Returning {len(records)} fallback records", flush=True)
    return [_normalize_record(record, "sentiment") for record in records]
    
    # Fallback to local sample file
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
    print("Loading summarization dataset...")
    cache_path = Path(__file__).resolve().parents[2] / "data" / "summarization_dataset" / "summarization_real.json"
    
    # Try to load from cache
    if cache_path.exists():
        try:
            records = _read_json_file(cache_path)
            print(f"Loaded summarization dataset from cache: {len(records)} records")
            return [_normalize_record(record, "summarization") for record in records]
        except Exception as e:
            print(f"Warning: Failed to load cached summarization dataset: {e}. Attempting to download...")
    
    # Try to download from HuggingFace
    if HF_AVAILABLE:
        try:
            print("Downloading summarization dataset from HuggingFace (limit: 50 for testing)...")
            dataset = load_dataset("abisee/cnn_dailymail", "3.0.0", split="validation")
            records = []
            for i, item in enumerate(dataset):
                if i >= 50:  # Reduced from 150 for debugging
                    break
                records.append({
                    "query": "Summarize: " + item["article"][:300],
                    "answer": item["highlights"],
                    "context": item["article"][:500],
                })
            
            # Cache the results
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with cache_path.open("w", encoding="utf-8") as handle:
                json.dump(records, handle, indent=2)
            print(f"Downloaded and cached summarization dataset: {len(records)} records")
            return [_normalize_record(record, "summarization") for record in records]
        except Exception as e:
            print(f"Warning: Failed to download summarization dataset from HuggingFace: {e}. Using fallback...")
    
    # Fallback to local sample file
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
