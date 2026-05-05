from typing import Optional

from .generator import TextGenerator, build_prompt


class NoRAGModel:
    def __init__(self, model_name: str = "google/flan-t5-small", device: int = -1):
        self.generator = TextGenerator(model_name=model_name, device=device)

    def generate(self, query: str, task: str, context: Optional[str] = None) -> str:
        prompt = build_prompt(query=query, task=task)
        return self.generator.generate(prompt)
