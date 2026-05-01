import os
import csv
import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    classification_report,
    confusion_matrix,
)

from conformer import Conformer


# -----------------------------
# Configuration
# -----------------------------
DATA_DIR = r"C:\Users\Grayson\comp690finalproject\bci_iv_2a_npz"
MODEL_SAVE_DIR = r"C:\Users\Grayson\comp690finalproject"

OVERALL_CSV = "cls_conformer_subject_results.csv"
PER_CLASS_CSV = "cls_conformer_per_class_results.csv"

BATCH_SIZE = 32
EPOCHS = 300
LR = 0.0002
NUM_CLASSES = 4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

subjects = [f"A{s:02d}" for s in range(1, 10)]

class_names = {
    0: "left_hand",
    1: "right_hand",
    2: "feet",
    3: "tongue",
}


# -----------------------------
# Dataset
# -----------------------------
class BCINPZDataset(Dataset):
    def __init__(self, npz_path, split="train"):
        data = np.load(npz_path, allow_pickle=True)

        if split == "train":
            X = data["X_train"]
            y = data["y_train"]
        elif split == "test":
            X = data["X_test"]
            y = data["y_test"]
        else:
            raise ValueError("split must be 'train' or 'test'")

        X = X[:, :, :1000]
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
def get_logits(model_output):
    if isinstance(model_output, tuple):
        return model_output[1]
    return model_output


def train_one_epoch(model, loader, optimizer, criterion):
    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    for X, y in loader:
        X = X.to(DEVICE)
        y = y.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(X)
        logits = get_logits(outputs)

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

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for X, y in loader:
            X = X.to(DEVICE)
            y = y.to(DEVICE)

            outputs = model(X)
            logits = get_logits(outputs)

            loss = criterion(logits, y)

            total_loss += loss.item() * y.size(0)

            preds = torch.argmax(logits, dim=1)

            correct += (preds == y).sum().item()
            total += y.size(0)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())

    return (
        total_loss / total,
        correct / total,
        np.array(all_labels),
        np.array(all_preds),
    )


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

    overall_results = []
    per_class_results = []

    with open(OVERALL_CSV, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Subject", "Accuracy", "Kappa"])

    with open(PER_CLASS_CSV, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Subject",
            "Class_Index",
            "Class_Name",
            "Class_Accuracy",
            "Precision",
            "Recall",
            "F1_Score",
            "Support",
        ])

    for subject in subjects:
        print("\n" + "=" * 60)
        print(f"Training subject {subject}")
        print("=" * 60)

        npz_path = os.path.join(DATA_DIR, f"{subject}_preprocessed_official.npz")
        save_path = os.path.join(MODEL_SAVE_DIR, f"conformer_{subject}_best.pt")

        train_dataset = BCINPZDataset(npz_path, split="train")
        test_dataset = BCINPZDataset(npz_path, split="test")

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

        total_params, trainable_params, non_trainable_params = count_parameters(model)

        print("Total params:", total_params)
        print("Trainable params:", trainable_params)
        print("Non-trainable params:", non_trainable_params)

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

            test_loss, test_acc, _, _ = evaluate(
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
                torch.save(model.state_dict(), save_path)
                print(f"  Saved best model with acc={best_acc:.4f}")

        print(f"\nBest test accuracy for {subject}: {best_acc:.4f}")
        print("Saved model:", save_path)

        model.load_state_dict(torch.load(save_path, map_location=DEVICE))

        test_loss, test_acc, y_test, y_pred = evaluate(
            model,
            test_loader,
            criterion,
        )

        overall_accuracy = accuracy_score(y_test, y_pred)
        overall_kappa = cohen_kappa_score(y_test, y_pred)

        print(f"{subject} overall accuracy: {overall_accuracy:.4f}")
        print(f"{subject} overall kappa: {overall_kappa:.4f}")

        overall_results.append((subject, overall_accuracy, overall_kappa))

        with open(OVERALL_CSV, mode="a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([subject, overall_accuracy, overall_kappa])

        report = classification_report(
            y_test,
            y_pred,
            labels=[0, 1, 2, 3],
            output_dict=True,
            zero_division=0,
        )

        cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2, 3])

        print("\nPer-class results:")

        for cls in range(NUM_CLASSES):
            class_total = cm[cls, :].sum()
            class_correct = cm[cls, cls]

            if class_total > 0:
                class_accuracy = class_correct / class_total
            else:
                class_accuracy = 0.0

            precision = report[str(cls)]["precision"]
            recall = report[str(cls)]["recall"]
            f1_score = report[str(cls)]["f1-score"]
            support = report[str(cls)]["support"]

            print(
                f"Class {cls} ({class_names[cls]}): "
                f"accuracy={class_accuracy:.4f}, "
                f"precision={precision:.4f}, "
                f"recall={recall:.4f}, "
                f"f1={f1_score:.4f}"
            )

            per_class_results.append((
                subject,
                cls,
                class_names[cls],
                class_accuracy,
                precision,
                recall,
                f1_score,
                support,
            ))

            with open(PER_CLASS_CSV, mode="a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    subject,
                    cls,
                    class_names[cls],
                    class_accuracy,
                    precision,
                    recall,
                    f1_score,
                    support,
                ])

    mean_accuracy = np.mean([r[1] for r in overall_results])
    mean_kappa = np.mean([r[2] for r in overall_results])

    print("\nFinal Overall Results")
    print("=" * 60)
    print(f"Mean accuracy: {mean_accuracy:.4f}")
    print(f"Mean kappa: {mean_kappa:.4f}")

    with open(OVERALL_CSV, mode="a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([])
        writer.writerow(["Mean", mean_accuracy, mean_kappa])

    print("\nMean Per-Class Results")
    print("=" * 60)

    with open(PER_CLASS_CSV, mode="a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([])
        writer.writerow([
            "Mean",
            "Class_Index",
            "Class_Name",
            "Class_Accuracy",
            "Precision",
            "Recall",
            "F1_Score",
            "Support",
        ])

        for cls in range(NUM_CLASSES):
            rows = [r for r in per_class_results if r[1] == cls]

            mean_class_accuracy = np.mean([r[3] for r in rows])
            mean_precision = np.mean([r[4] for r in rows])
            mean_recall = np.mean([r[5] for r in rows])
            mean_f1 = np.mean([r[6] for r in rows])
            total_support = np.sum([r[7] for r in rows])

            print(
                f"Class {cls} ({class_names[cls]}): "
                f"accuracy={mean_class_accuracy:.4f}, "
                f"precision={mean_precision:.4f}, "
                f"recall={mean_recall:.4f}, "
                f"f1={mean_f1:.4f}"
            )

            writer.writerow([
                "Mean",
                cls,
                class_names[cls],
                mean_class_accuracy,
                mean_precision,
                mean_recall,
                mean_f1,
                total_support,
            ])


if __name__ == "__main__":
    main()