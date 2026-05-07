import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root / "src"))

from models.confidence_model import ConfidencePredictor


class ConfidenceDataset(Dataset):
    def __init__(self, records):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        record = self.records[idx]
        query = record["query"]
        document = record["document"]
        label = float(record["label"])
        return query, document, torch.tensor(label, dtype=torch.float32)


def train():
    dataset_path = project_root / "data" / "confidence_training.json"
    with dataset_path.open("r", encoding="utf-8") as handle:
        records = json.load(handle)

    if not records:
        raise ValueError(f"No training records found at {dataset_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    predictor = ConfidencePredictor(device=device)
    train_dataset = ConfidenceDataset(records)
    loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
    optimizer = torch.optim.AdamW(predictor.model.parameters(), lr=2e-5)
    loss_fn = torch.nn.BCELoss()
    predictor.model.train()

    for epoch in range(4):
        epoch_loss = 0.0
        for queries, documents, labels in loader:
            inputs = [f"{query} [SEP] {document}" for query, document in zip(queries, documents)]
            embeddings = predictor.embedder.encode(
                inputs,
                convert_to_tensor=True,
                device=device,
                normalize_embeddings=False,
            )
            embeddings = embeddings.clone().detach()
            outputs = predictor.model(embeddings).squeeze(-1)
            loss = loss_fn(outputs, labels.to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * labels.size(0)
        print(f"Epoch {epoch + 1}/4 loss={epoch_loss / len(train_dataset):.4f}")

    output_path = project_root / "src" / "models" / "confidence_model.pt"
    predictor.save(output_path)
    print(f"Saved trained confidence model to {output_path}")


if __name__ == "__main__":
    train()
