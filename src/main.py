import json
import logging
import sys
from pathlib import Path
from typing import Dict, List

from ingestion.load_data import (
    load_qa_dataset,
    load_sentiment_dataset,
    load_summarization_dataset,
)
from preprocessing.chunking import chunk_dataset, clean_text, normalize_dataset
from retrieval.hybrid import HybridRetriever
from models.adaptive_rag import AdaptiveRAGModel
from models.no_rag import NoRAGModel
from models.rerank_rag import RerankRAGModel
from models.standard_rag import StandardRAGModel
from models.generator import build_prompt
from evaluation.evaluator import Evaluator


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


def _flatten_context(context) -> str:
    if isinstance(context, list):
        return " \n ".join(str(c) for c in context)
    return str(context)


def _run_model_batch(
    dataset: List[Dict],
    task: str,
    retriever,
    evaluator: Evaluator,
) -> Dict[str, object]:
    no_rag = NoRAGModel()
    standard_rag = StandardRAGModel(retriever=retriever)
    rerank_rag = RerankRAGModel(retriever=retriever)
    adaptive_rag = AdaptiveRAGModel(retriever=retriever)

    predictions = {
        "No-RAG": [],
        "Standard-RAG": [],
        "Re-ranking-RAG": [],
        "Adaptive-RAG": [],
    }
    references = []
    contexts = []
    prompts = {model: [] for model in predictions}
    latencies = {model: [] for model in predictions}

    for item_index, item in enumerate(dataset):
        query = clean_text(str(item.get("query", "")))
        reference = clean_text(str(item.get("answer", "")))
        context_text = _flatten_context(item.get("context", ""))
        references.append(reference)
        contexts.append(context_text)

        # No-RAG
        prompt_no_rag = build_prompt(query=query, task=task)
        output_no_rag, latency_no_rag = evaluator.timed_call(no_rag.generate, query=query, task=task)
        logger.info("[No-RAG] item=%s output=%s", item_index, output_no_rag)
        predictions["No-RAG"].append(output_no_rag)
        prompts["No-RAG"].append(prompt_no_rag)
        latencies["No-RAG"].append(latency_no_rag)

        # Standard RAG
        retrieved = retriever.retrieve(query, top_k=1)
        prompt_standard = build_prompt(query=query, task=task, retrieved_docs=retrieved)
        output_standard, latency_standard = evaluator.timed_call(standard_rag.generate, query=query, task=task, top_k=1)
        logger.info("[Standard-RAG] item=%s retrieved=%s", item_index, [doc.get("id") for doc in retrieved])
        predictions["Standard-RAG"].append(output_standard)
        prompts["Standard-RAG"].append(prompt_standard)
        latencies["Standard-RAG"].append(latency_standard)

        # Re-ranking RAG
        retrieved_rerank = retriever.retrieve(query, top_k=2)
        reranked_docs = rerank_rag._rerank(query=query, docs=retrieved_rerank, top_n=1)
        prompt_rerank = build_prompt(query=query, task=task, retrieved_docs=reranked_docs)
        output_rerank, latency_rerank = evaluator.timed_call(rerank_rag.generate, query=query, task=task, top_k=2, top_n=1)
        logger.info("[Re-ranking-RAG] item=%s reranked_ids=%s", item_index, [doc.get("id") for doc in reranked_docs])
        predictions["Re-ranking-RAG"].append(output_rerank)
        prompts["Re-ranking-RAG"].append(prompt_rerank)
        latencies["Re-ranking-RAG"].append(latency_rerank)

        # Adaptive RAG
        retrieved_adaptive = retriever.retrieve(query, top_k=2)
        adaptive_prompt = build_prompt(query=query, task=task, retrieved_docs=retrieved_adaptive)
        output_adaptive, latency_adaptive = evaluator.timed_call(adaptive_rag.generate, query=query, task=task, top_k=2)
        logger.info("[Adaptive-RAG] item=%s output=%s", item_index, output_adaptive)
        predictions["Adaptive-RAG"].append(output_adaptive)
        prompts["Adaptive-RAG"].append(adaptive_prompt)
        latencies["Adaptive-RAG"].append(latency_adaptive)

    model_results = []
    for model_name, preds in predictions.items():
        metrics = evaluator.evaluate(
            task=task,
            predictions=preds,
            references=references,
            contexts=contexts,
            prompts=prompts[model_name],
            latencies=latencies[model_name],
        )
        model_results.append(
            {
                "model": model_name,
                "dataset": task,
                "metrics": metrics,
            }
        )
    return {
        "dataset": task,
        "results": model_results,
    }


def main():
    project_root = Path(__file__).resolve().parents[0]
    logging.info("Loading datasets from %s", project_root)

    qa_data = load_qa_dataset()
    sentiment_data = load_sentiment_dataset()
    summarization_data = load_summarization_dataset()

    evaluator = Evaluator()
    all_experiment_results = []

    for task_name, dataset in [
        ("qa", qa_data),
        ("sentiment", sentiment_data),
        ("summarization", summarization_data),
    ]:
        normalized = normalize_dataset(dataset)
        normalized = normalized[:10]  # scale up to 10 items
        print("Dataset size:", len(normalized))
        chunks = chunk_dataset(normalized, task=task_name, chunk_size=300, overlap=60)
        logger.info("[%s] Created %d document chunks", task_name, len(chunks))
        retriever = HybridRetriever()
        retriever.fit(chunks)
        experiment = _run_model_batch(dataset=normalized, task=task_name, retriever=retriever, evaluator=evaluator)
        all_experiment_results.append(experiment)

    results_path = project_root.parent / "results" / "outputs.json"
    with results_path.open("w", encoding="utf-8") as handle:
        json.dump(all_experiment_results, handle, indent=2)
    logger.info("Saved experiment results to %s", results_path)

    print("\n===== Experiment Summary =====")
    for experiment in all_experiment_results:
        print(f"Dataset: {experiment['dataset']}")
        for result in experiment["results"]:
            metrics = result["metrics"]
            print(f"  - {result['model']}: {metrics}")
        print()


if __name__ == "__main__":
    main()
