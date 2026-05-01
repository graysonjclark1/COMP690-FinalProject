import os
import sys
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from conformer import Conformer


# -----------------------------
# Configuration
# -----------------------------
NPZ_PATH = r"C:\Users\Grayson\comp690finalproject\bci_iv_2a_npz\A01_preprocessed_official.npz"
SAVE_PATH = r"C:\Users\Grayson\comp690finalproject\conformer_A01_best.pt"

BATCH_SIZE = 32
EPOCHS = 300
LR = 0.0002
NUM_CLASSES = 4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# -----------------------------
# Dataset
# -----------------------------
class BCINPZDataset(Dataset):
    def __init__(self, npz_path, split="train"):
        data = np.load(npz_path, allow_pickle=True)

        if split == "train":
            X = data["X_train"]  # (trials, channels, time)
            y = data["y_train"]
        elif split == "test":
            X = data["X_test"]
            y = data["y_test"]
        else:
            raise ValueError("split must be 'train' or 'test'")
        
        # Trim to 1000 samples
        X = X[:, :, :1000]

        # Conformer expects CNN-style EEG input:
        # (batch, 1, channels, time)
        X = X[:, np.newaxis, :, :]

        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

        print(f"{split} X:", self.X.shape)
        print(f"{split} y:", self.y.shape)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# -----------------------------
# Train / eval helpers
# -----------------------------
def train_one_epoch(model, loader, optimizer, criterion):
    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    for X, y in loader:
        X = X.to(DEVICE)
        y = y.to(DEVICE)

        optimizer.zero_grad()

        # logits = model(X)

        outputs = model(X)

        if isinstance(outputs, tuple):
            logits = outputs[1]
        else:
            logits = outputs

        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * y.size(0)
        preds = torch.argmax(logits, dim=1)

        correct += (preds == y).sum().item()
        total += y.size(0)

    return total_loss / total, correct / total


def evaluate(model, loader, criterion):
    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for X, y in loader:
            X = X.to(DEVICE)
            y = y.to(DEVICE)

            # logits = model(X)

            outputs = model(X)

            if isinstance(outputs, tuple):
                logits = outputs[1]
            else:
                logits = outputs

            loss = criterion(logits, y)

            total_loss += loss.item() * y.size(0)
            preds = torch.argmax(logits, dim=1)

            correct += (preds == y).sum().item()
            total += y.size(0)

    return total_loss / total, correct / total


def count_parameters(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    non_trainable_params = total_params - trainable_params

    return total_params, trainable_params, non_trainable_params


# -----------------------------
# Main
# -----------------------------
def main():
    print("Using device:", DEVICE)

    train_dataset = BCINPZDataset(NPZ_PATH, split="train")
    test_dataset = BCINPZDataset(NPZ_PATH, split="test")

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    model = Conformer(
        emb_size=40,
        depth=6,
        n_classes=NUM_CLASSES,
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LR,
        betas=(0.5, 0.999),
    )

    best_acc = 0.0

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
        )

        test_loss, test_acc = evaluate(
            model,
            test_loader,
            criterion,
        )

        print(
            f"Epoch {epoch:03d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.4f} | "
            f"Test Loss: {test_loss:.4f} | "
            f"Test Acc: {test_acc:.4f}"
        )

        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), SAVE_PATH)
            print(f"  Saved best model with acc={best_acc:.4f}")

    print("\nBest test accuracy:", best_acc)
    print("Saved model:", SAVE_PATH)

    # Best test accuracy: 0.6527777777777778
#     TMIN = 0.5
# TMAX = 4.0
# LOW_CUT = 4.0
# HIGH_CUT = 38.0
# Saved model: C:\Users\Grayson\comp690finalproject\conformer_A01_best.pt


# Best test accuracy: 0.8402777777777778
# Saved model: C:\Users\Grayson\comp690finalproject\conformer_A01_best.pt


if __name__ == "__main__":
    main()