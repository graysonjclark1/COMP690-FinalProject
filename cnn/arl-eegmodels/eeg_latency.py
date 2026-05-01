import time
import csv
import os
from datetime import datetime

import numpy as np
import tensorflow as tf

from EEGModels import EEGNet


N_CLASSES = 4
CHANNELS = 22
TIME_SAMPLES = 1000

BATCH_SIZE = 1
WARMUP_RUNS = 20
TIMED_RUNS = 200

CSV_FILE = "eegnet_latency_results.csv"


def count_parameters(model):
    return model.count_params()


def save_to_csv(row):
    file_exists = os.path.isfile(CSV_FILE)

    with open(CSV_FILE, mode="a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())

        if not file_exists:
            writer.writeheader()

        writer.writerow(row)


def benchmark_model(model, input_tensor, name):
    # Warmup
    for _ in range(WARMUP_RUNS):
        _ = model(input_tensor, training=False)

    times = []

    for _ in range(TIMED_RUNS):
        start = time.perf_counter()

        _ = model(input_tensor, training=False)

        # Ensures TensorFlow finishes work before timing stops
        if tf.config.list_physical_devices("GPU"):
            tf.experimental.async_wait()

        end = time.perf_counter()
        times.append(end - start)

    times = np.array(times)

    avg_latency_ms = times.mean() * 1000
    std_latency_ms = times.std() * 1000
    min_latency_ms = times.min() * 1000
    max_latency_ms = times.max() * 1000
    throughput = BATCH_SIZE / times.mean()

    total_params = count_parameters(model)

    print(f"\n{name}")
    print("-" * len(name))
    print(f"Parameters:   {total_params:,}")
    print(f"Avg latency:  {avg_latency_ms:.3f} ms")
    print(f"Std latency:  {std_latency_ms:.3f} ms")
    print(f"Min latency:  {min_latency_ms:.3f} ms")
    print(f"Max latency:  {max_latency_ms:.3f} ms")
    print(f"Throughput:   {throughput:.2f} samples/sec")

    row = {
        "timestamp": datetime.now().isoformat(),
        "model": name,
        "framework": "TensorFlow",
        "device": "GPU" if tf.config.list_physical_devices("GPU") else "CPU",
        "batch_size": BATCH_SIZE,
        "avg_latency_ms": avg_latency_ms,
        "std_latency_ms": std_latency_ms,
        "min_latency_ms": min_latency_ms,
        "max_latency_ms": max_latency_ms,
        "throughput_samples_per_sec": throughput,
        "total_params": total_params,
    }

    save_to_csv(row)


def main():
    print("Using TensorFlow")
    print("GPUs:", tf.config.list_physical_devices("GPU"))

    dummy_input = np.random.randn(
        BATCH_SIZE,
        CHANNELS,
        TIME_SAMPLES,
        1
    ).astype(np.float32)

    model = EEGNet(
        nb_classes=N_CLASSES,
        Chans=CHANNELS,
        Samples=TIME_SAMPLES
    )

    # Build model before counting/timing
    _ = model(dummy_input, training=False)

    benchmark_model(model, dummy_input, "EEGNet")


if __name__ == "__main__":
    main()



#     EEGNet
# ------
# Parameters:   3,524
# Avg latency:  6.577 ms
# Std latency:  6.442 ms
# Min latency:  5.451 ms
# Max latency:  97.264 ms
# Throughput:   152.04 samples/sec