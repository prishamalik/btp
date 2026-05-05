import re
from typing import List, Sequence

from rouge_score import rouge_scorer


def _normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def exact_match(prediction: str, target: str) -> int:
    return int(_normalize_text(prediction) == _normalize_text(target))


def f1_score(prediction: str, target: str) -> float:
    pred_tokens = _normalize_text(prediction).split()
    target_tokens = _normalize_text(target).split()
    if not pred_tokens or not target_tokens:
        return 0.0
    common = set(pred_tokens) & set(target_tokens)
    if not common:
        return 0.0
    precision = len(common) / len(pred_tokens)
    recall = len(common) / len(target_tokens)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def accuracy(predictions: Sequence[str], references: Sequence[str]) -> float:
    if not predictions:
        return 0.0
    correct = sum(1 for pred, ref in zip(predictions, references) if _normalize_text(pred) == _normalize_text(ref))
    return correct / len(predictions)


def rouge_scores(predictions: Sequence[str], references: Sequence[str]) -> dict:
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    total = {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
    count = 0
    for pred, ref in zip(predictions, references):
        scores = scorer.score(ref, pred)
        total["rouge1"] += scores["rouge1"].fmeasure
        total["rouge2"] += scores["rouge2"].fmeasure
        total["rougeL"] += scores["rougeL"].fmeasure
        count += 1
    if count == 0:
        return {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
    return {k: total[k] / count for k in total}


def hallucination_rate(predictions: Sequence[str], contexts: Sequence[str], threshold: float = 0.3) -> float:
    if not predictions:
        return 0.0
    hallucinated = 0
    for pred, ctx in zip(predictions, contexts):
        if "Not found in context" in pred:
            hallucinated += 1
            continue
        pred_tokens = set(_normalize_text(pred).split())
        context_tokens = set(_normalize_text(ctx).split())
        if not pred_tokens:
            hallucinated += 1
            continue
        overlap = pred_tokens.intersection(context_tokens)
        ratio = len(overlap) / len(pred_tokens)
        if ratio < threshold:
            hallucinated += 1
    return hallucinated / len(predictions)


def token_usage(predictions: Sequence[str], prompts: Sequence[str]) -> dict:
    def count(text: str) -> int:
        return len(_normalize_text(text).split())
    total_pred = sum(count(pred) for pred in predictions)
    total_prompt = sum(count(prompt) for prompt in prompts)
    total = total_pred + total_prompt
    n = len(predictions)
    return {
        "average_output_tokens": total_pred / n if n else 0.0,
        "average_prompt_tokens": total_prompt / n if n else 0.0,
        "average_total_tokens": total / n if n else 0.0,
    }
