import time
import torch
import numpy as np
import csv
import os
from datetime import datetime

from conformer import Conformer, CNNOnlyConformer


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

N_CLASSES = 4
CHANNELS = 22
TIME_SAMPLES = 1000

BATCH_SIZE = 1
WARMUP_RUNS = 20
TIMED_RUNS = 200

CSV_FILE = "conformer_latency_results.csv"


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def save_to_csv(row):
    file_exists = os.path.isfile(CSV_FILE)

    with open(CSV_FILE, mode="a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())

        if not file_exists:
            writer.writeheader()

        writer.writerow(row)


def benchmark_model(model, input_tensor, name):
    model = model.to(DEVICE)
    model.eval()
    input_tensor = input_tensor.to(DEVICE)

    with torch.no_grad():
        for _ in range(WARMUP_RUNS):
            _ = model(input_tensor)

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()

    times = []

    with torch.no_grad():
        for _ in range(TIMED_RUNS):
            start = time.perf_counter()
            _ = model(input_tensor)

            if DEVICE.type == "cuda":
                torch.cuda.synchronize()

            end = time.perf_counter()
            times.append(end - start)

    times = np.array(times)

    avg_latency_ms = times.mean() * 1000
    std_latency_ms = times.std() * 1000
    min_latency_ms = times.min() * 1000
    max_latency_ms = times.max() * 1000
    throughput = BATCH_SIZE / times.mean()

    total_params, trainable_params = count_parameters(model)

    print(f"\n{name}")
    print("-" * len(name))
    print(f"Parameters:        {total_params:,}")
    print(f"Trainable params:  {trainable_params:,}")
    print(f"Avg latency:       {avg_latency_ms:.3f} ms")
    print(f"Std latency:       {std_latency_ms:.3f} ms")
    print(f"Min latency:       {min_latency_ms:.3f} ms")
    print(f"Max latency:       {max_latency_ms:.3f} ms")
    print(f"Throughput:        {throughput:.2f} samples/sec")

    row = {
        "timestamp": datetime.now().isoformat(),
        "model": name,
        "device": str(DEVICE),
        "batch_size": BATCH_SIZE,
        "avg_latency_ms": avg_latency_ms,
        "std_latency_ms": std_latency_ms,
        "min_latency_ms": min_latency_ms,
        "max_latency_ms": max_latency_ms,
        "throughput_samples_per_sec": throughput,
        "total_params": total_params,
        "trainable_params": trainable_params,
    }

    save_to_csv(row)


def main():
    print(f"Using device: {DEVICE}")

    dummy_input = torch.randn(
        BATCH_SIZE,
        1,
        CHANNELS,
        TIME_SAMPLES
    )

    models = {
        "Conformer": Conformer(
            emb_size=40,
            depth=6,
            n_classes=N_CLASSES
        ),
        "CNN-only Conformer": CNNOnlyConformer(
            emb_size=40,
            n_classes=N_CLASSES
        )
    }

    for name, model in models.items():
        try:
            benchmark_model(model, dummy_input, name)
        except Exception as e:
            print(f"\n{name}")
            print("-" * len(name))
            print(f"Benchmark failed: {e}")


if __name__ == "__main__":
    main()