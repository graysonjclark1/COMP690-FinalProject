import os
import csv
import numpy as np
import tensorflow as tf

from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import ModelCheckpoint
from sklearn.metrics import accuracy_score, cohen_kappa_score

from EEGModels import EEGNet


data_dir = r"C:\Users\Grayson\comp690finalproject\bci_iv_2a_npz"
output_csv = "eegnet_subject_results.csv"

subjects = [f"A{s:02d}" for s in range(1, 10)]

results = []

# Create CSV and write header
with open(output_csv, mode="w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Subject", "Accuracy", "Kappa"])


for subject in subjects:
    print("\n" + "=" * 50)
    print(f"Training subject {subject}")
    print("=" * 50)

    npz_path = os.path.join(data_dir, f"{subject}_preprocessed_official.npz")
    data = np.load(npz_path, allow_pickle=True)

    X_train = data["X_train_4d"][:, :, :, :1000]
    X_test  = data["X_test_4d"][:, :, :, :1000]

    y_train = data["y_train"]
    y_test  = data["y_test"]

    X_train = np.transpose(X_train, (0, 2, 3, 1))
    X_test  = np.transpose(X_test, (0, 2, 3, 1))

    y_train_cat = to_categorical(y_train, num_classes=4)
    y_test_cat  = to_categorical(y_test, num_classes=4)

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

    accuracy = accuracy_score(y_test, y_pred)
    kappa = cohen_kappa_score(y_test, y_pred)

    print(f"{subject} accuracy: {accuracy:.4f}")
    print(f"{subject} kappa: {kappa:.4f}")

    results.append((subject, accuracy, kappa))

    # Append to CSV after each subject (safer if run crashes)
    with open(output_csv, mode="a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([subject, accuracy, kappa])


# Compute averages
mean_acc = np.mean([r[1] for r in results])
mean_kappa = np.mean([r[2] for r in results])

print("\nFinal Results")
print("=" * 50)
print(f"Mean accuracy: {mean_acc:.4f}")
print(f"Mean kappa: {mean_kappa:.4f}")

# Write averages to CSV
with open(output_csv, mode="a", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([])
    writer.writerow(["Mean", mean_acc, mean_kappa])