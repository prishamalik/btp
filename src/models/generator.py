from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


class TextGenerator:
    def __init__(self, model_name: str = "google/flan-t5-small", device: int = -1):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        self.device = device
        if self.device >= 0:
            self.model.to(self.device)

    def generate(self, prompt: str, max_new_tokens: int = 50) -> str:
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        if self.device >= 0:
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
        outputs = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        result = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return result.strip()


def build_prompt(query: str, task: str, retrieved_docs: list = None, preliminary_answer: str = None) -> str:
    if task == "qa":
        if retrieved_docs:
            context = "\n\n".join([f"Document {i+1}: {doc.get('text', '')}" for i, doc in enumerate(retrieved_docs)])
            prompt = f"""
You are a helpful AI assistant.

Answer ONLY using the information from the context below.
If the answer is not in the context, say "Not found in context".

Context:
{context}

Question:
{query}

Answer:
"""
        else:
            prompt = f"Answer the question: {query}"
    elif task == "sentiment":
        prompt = f"Classify the sentiment of the review as positive or negative. Review: {query}"
    elif task == "summarization":
        prompt = f"Summarize the following text: {query}"
    else:
        prompt = query
    return prompt
