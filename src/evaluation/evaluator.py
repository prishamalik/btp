import time
from typing import Dict, Iterable, List, Tuple, Optional

from .metrics import (
    accuracy,
    exact_match,
    f1_score,
    hallucination_rate,
    rouge_scores,
    token_usage,
)


class Evaluator:
    def __init__(self):
        pass

    def evaluate(
        self,
        task: str,
        predictions: Iterable[str],
        references: Iterable[str],
        contexts: Iterable[str],
        prompts: Iterable[str],
        latencies: Iterable[float],
        extra_metrics: Optional[Dict[str, object]] = None,
    ) -> Dict[str, object]:
        predictions = list(predictions)
        references = list(references)
        contexts = list(contexts)
        prompts = list(prompts)
        latencies = list(latencies)
        metrics = {}
        if task == "qa":
            metrics["exact_match"] = sum(exact_match(pred, ref) for pred, ref in zip(predictions, references)) / len(predictions) if predictions else 0.0
            metrics["f1"] = sum(f1_score(pred, ref) for pred, ref in zip(predictions, references)) / len(predictions) if predictions else 0.0
            rouge = rouge_scores(predictions, references)
            metrics.update(rouge)
        elif task == "sentiment":
            metrics["accuracy"] = accuracy(predictions, references)
            rouge = rouge_scores(predictions, references)
            metrics.update({"rouge1": rouge["rouge1"], "rougeL": rouge["rougeL"]})
        elif task == "summarization":
            rouge = rouge_scores(predictions, references)
            metrics.update(rouge)
        metrics["hallucination_rate"] = hallucination_rate(predictions, contexts)
        metrics["latency_ms"] = sum(latencies) * 1000.0 / len(latencies) if latencies else 0.0
        token_stats = token_usage(predictions, prompts)
        metrics.update(token_stats)
        if extra_metrics:
            metrics.update(extra_metrics)
        return metrics

    def timed_call(self, function, *args, **kwargs) -> Tuple[str, float]:
        start = time.time()
        output = function(*args, **kwargs)
        end = time.time()
        return output, end - start
