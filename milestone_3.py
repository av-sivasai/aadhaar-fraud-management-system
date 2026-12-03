"""Milestone 3: PyTorch CNN classifier training for Aadhaar document fraud detection."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from config import DEFAULT_MODEL_PATH, DEFAULT_PROCESSED_DIR


class AadhaarFraudCNN(nn.Module):
    """Compact CNN for binary genuine vs. fraud classification on grayscale card images."""

    def __init__(self, img_size: int = 64) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        feat_dim = img_size // 4
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * feat_dim * feat_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def load_dataset(data_dir: Path, img_size: int = 64) -> Tuple[np.ndarray, np.ndarray]:
    """Load preprocessed images and binary labels from metadata.csv."""
    csv_path = data_dir / "metadata.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"Metadata file not found: {csv_path}. Run Image_augmentation.py or milestone_1.py first."
        )

    df = pd.read_csv(csv_path)
    images = []
    labels = []

    for _, row in df.iterrows():
        img_path = data_dir / str(row["file_name"])
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        resized = cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_AREA)
        images.append(resized)
        labels.append(1.0 if str(row["label"]).strip().lower() == "fraud" else 0.0)

    if not images:
        raise ValueError(f"No readable images referenced by {csv_path}")

    X = (np.asarray(images, dtype=np.float32) / 255.0).reshape(-1, 1, img_size, img_size)
    y = np.asarray(labels, dtype=np.float32)
    return X, y


def train_model(
    data_dir: Path,
    model_out: Path,
    img_size: int = 64,
    epochs: int = 10,
    batch_size: int = 32,
    lr: float = 1e-3,
    seed: int = 42,
) -> AadhaarFraudCNN:
    """Train and evaluate the CNN model, saving weights to model_out."""
    torch.manual_seed(seed)
    X, y = load_dataset(data_dir, img_size=img_size)

    unique_classes = np.unique(y)
    stratify_labels = y if len(unique_classes) > 1 else None
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=stratify_labels
    )

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val)),
        batch_size=batch_size,
        shuffle=False,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AadhaarFraudCNN(img_size=img_size).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            logits = model(batch_x).squeeze(1)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(batch_x)

        train_loss /= len(X_train)

        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                preds = (torch.sigmoid(model(batch_x).squeeze(1)) >= 0.5).float()
                correct += int((preds == batch_y).sum().item())
                total += len(batch_y)

        val_acc = (correct / total) * 100.0 if total else 0.0
        print(f"Epoch {epoch:02d}/{epochs} - Train Loss: {train_loss:.4f} - Val Accuracy: {val_acc:.2f}%")

    model_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_out)
    print(f"Model saved to: {model_out}")
    return model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Milestone 3: Train Aadhaar fraud CNN classifier.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_PROCESSED_DIR, help="Processed dataset folder")
    parser.add_argument("--model-out", type=Path, default=DEFAULT_MODEL_PATH, help="Output model weights path")
    parser.add_argument("--img-size", type=int, default=64, help="Input image size (multiple of 4)")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(f"Loading processed dataset from: {args.data_dir}")
    train_model(
        data_dir=args.data_dir,
        model_out=args.model_out,
        img_size=args.img_size,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )


if __name__ == "__main__":
    main()
