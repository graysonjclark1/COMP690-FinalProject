import os
import csv
import numpy as np
import tensorflow as tf

from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import ModelCheckpoint
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    classification_report,
    confusion_matrix,
)

from EEGModels import EEGNet


data_dir = r"C:\Users\Grayson\comp690finalproject\bci_iv_2a_npz"

overall_csv = "eegnet_subject_results2.csv"
per_class_csv = "eegnet_per_class_results.csv"

subjects = [f"A{s:02d}" for s in range(1, 10)]

class_names = {
    0: "left_hand",
    1: "right_hand",
    2: "feet",
    3: "tongue",
}

overall_results = []
per_class_results = []


# Write overall CSV header
with open(overall_csv, mode="w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Subject", "Accuracy", "Kappa"])


# Write per-class CSV header
with open(per_class_csv, mode="w", newline="") as f:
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
    print("\n" + "=" * 50)
    print(f"Training subject {subject}")
    print("=" * 50)

    npz_path = os.path.join(data_dir, f"{subject}_preprocessed_official.npz")

    data = np.load(npz_path, allow_pickle=True)

    X_train = data["X_train_4d"][:, :, :, :1000]
    X_test = data["X_test_4d"][:, :, :, :1000]

    y_train = data["y_train"]
    y_test = data["y_test"]

    # Convert PyTorch-style format:
    # (trials, 1, channels, time)
    # to Keras EEGNet format:
    # (trials, channels, time, 1)
    X_train = np.transpose(X_train, (0, 2, 3, 1))
    X_test = np.transpose(X_test, (0, 2, 3, 1))

    y_train_cat = to_categorical(y_train, num_classes=4)
    y_test_cat = to_categorical(y_test, num_classes=4)

    model = EEGNet(
        nb_classes=4,
        Chans=22,
        Samples=1000,
        dropoutRate=0.5,
        kernLength=64,
        F1=8,
        D=2,
        F2=16,
        dropoutType="Dropout",
    )

    total_params = model.count_params()

    trainable_params = np.sum([
        np.prod(v.shape) for v in model.trainable_weights
    ])

    non_trainable_params = np.sum([
        np.prod(v.shape) for v in model.non_trainable_weights
    ])

    print("Total params:", total_params)
    print("Trainable params:", trainable_params)
    print("Non-trainable params:", non_trainable_params)

    model.compile(
        loss="categorical_crossentropy",
        optimizer="adam",
        metrics=["accuracy"],
    )

    weights_path = f"{subject}_EEGNet_best.weights.h5"

    checkpointer = ModelCheckpoint(
        filepath=weights_path,
        monitor="val_accuracy",
        save_best_only=True,
        save_weights_only=True,
        mode="max",
        verbose=1,
    )

    model.fit(
        X_train,
        y_train_cat,
        batch_size=32,
        epochs=300,
        validation_data=(X_test, y_test_cat),
        callbacks=[checkpointer],
        verbose=1,
    )

    model.load_weights(weights_path)

    y_pred_probs = model.predict(X_test)
    y_pred = np.argmax(y_pred_probs, axis=1)

    overall_accuracy = accuracy_score(y_test, y_pred)
    overall_kappa = cohen_kappa_score(y_test, y_pred)

    print(f"{subject} overall accuracy: {overall_accuracy:.4f}")
    print(f"{subject} overall kappa: {overall_kappa:.4f}")

    overall_results.append((subject, overall_accuracy, overall_kappa))

    with open(overall_csv, mode="a", newline="") as f:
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

    for cls in range(4):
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

        with open(per_class_csv, mode="a", newline="") as f:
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
print("=" * 50)
print(f"Mean accuracy: {mean_accuracy:.4f}")
print(f"Mean kappa: {mean_kappa:.4f}")

with open(overall_csv, mode="a", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([])
    writer.writerow(["Mean", mean_accuracy, mean_kappa])


# Per-class averages across subjects
print("\nMean Per-Class Results")
print("=" * 50)

with open(per_class_csv, mode="a", newline="") as f:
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

    for cls in range(4):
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
