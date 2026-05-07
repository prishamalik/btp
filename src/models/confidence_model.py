import torch
import torch.nn as nn
from pathlib import Path
from sentence_transformers import SentenceTransformer


class ConfidencePredictor:
    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        device: str | int | torch.device | None = None,
        checkpoint_path: str | Path | None = None,
    ):
        if isinstance(device, int) and device >= 0:
            self.device = torch.device(f"cuda:{device}")
        elif isinstance(device, int) and device < 0:
            self.device = torch.device("cpu")
        else:
            self.device = device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        self.embedder = SentenceTransformer(model_name)
        self.embedder.to(self.device)
        self.model = nn.Sequential(
            nn.Linear(384, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid(),
        )
        self.model.to(self.device)
        if checkpoint_path is not None:
            self.load(checkpoint_path)

    def predict(self, query: str, document: str) -> float:
        self.model.eval()
        with torch.no_grad():
            text = f"{query} [SEP] {document}"
            embeddings = self.embedder.encode(
                [text],
                convert_to_tensor=True,
                device=self.device,
                normalize_embeddings=False,
            )
            output = self.model(embeddings).squeeze(-1)
            return float(output.cpu().item())

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), path)

    def load(self, path: str | Path) -> None:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Confidence model checkpoint not found: {path}")
        self.model.load_state_dict(torch.load(path, map_location=self.device))
