from typing import List

from .generator import TextGenerator, build_prompt


class StandardRAGModel:
    def __init__(self, retriever, model_name: str = "google/flan-t5-small", device: int = -1):
        self.retriever = retriever
        self.generator = TextGenerator(model_name=model_name, device=device)

    def generate(self, query: str, task: str, top_k: int = 3) -> str:
        retrieved = self.retriever.retrieve(query, top_k=top_k)
        prompt = build_prompt(query=query, task=task, retrieved_docs=retrieved)
        return self.generator.generate(prompt)
