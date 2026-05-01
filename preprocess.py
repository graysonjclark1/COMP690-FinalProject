import os
import re
import numpy as np
import mne
from scipy.io import loadmat


# -----------------------------
# Configuration
# -----------------------------
TMIN = 2.0
TMAX = 6.0
LOW_CUT = 4.0
HIGH_CUT = 38.0


# -----------------------------
# Load helpers
# -----------------------------
def load_gdf_raw(gdf_path):
    return mne.io.read_raw_gdf(gdf_path, preload=True, verbose=False)


def load_mat_labels(mat_path):
    mat = loadmat(mat_path)

    if "classlabel" not in mat:
        raise ValueError(f"'classlabel' not found in {mat_path}. Keys: {mat.keys()}")

    y = mat["classlabel"].squeeze().astype(np.int64)

    # Convert labels from 1–4 to 0–3
    if y.min() == 1:
        y = y - 1

    return y


def pick_eeg_channels(raw):
    # BCI IV 2a has 22 EEG channels followed by 3 EOG channels
    raw.pick(range(22))
    return raw


def bandpass_filter(raw, low_cut=LOW_CUT, high_cut=HIGH_CUT):
    raw.filter(
        l_freq=low_cut,
        h_freq=high_cut,
        fir_design="firwin",
        verbose=False,
    )
    return raw


# -----------------------------
# Epoch extraction
# -----------------------------
def extract_epochs_from_gdf(raw, labels, tmin=TMIN, tmax=TMAX):
    events, event_id_map = mne.events_from_annotations(raw, verbose=False)

    # BCI IV 2a:
    # 768 = trial start
    # 783 = unknown cue, often used in E files
    if "768" in event_id_map:
        trial_code = event_id_map["768"]
    elif "783" in event_id_map:
        trial_code = event_id_map["783"]
    else:
        raise ValueError(f"No trial marker 768 or 783 found. Event map: {event_id_map}")

    trial_events = events[events[:, 2] == trial_code].copy()

    if len(trial_events) != len(labels):
        raise ValueError(
            f"Trial/label mismatch: found {len(trial_events)} trials "
            f"but {len(labels)} labels."
        )

    epochs = mne.Epochs(
        raw,
        trial_events,
        event_id={"trial": trial_code},
        tmin=tmin,
        tmax=tmax,
        baseline=None,
        preload=True,
        picks="eeg",
        verbose=False,
    )

    X = epochs.get_data(copy=True)  # (trials, channels, time)
    return X, labels, epochs


def preprocess_gdf_with_mat(gdf_path, mat_path):
    raw = load_gdf_raw(gdf_path)
    raw = pick_eeg_channels(raw)
    raw = bandpass_filter(raw)

    labels = load_mat_labels(mat_path)
    X, y, epochs = extract_epochs_from_gdf(raw, labels)

    return X, y, epochs


# -----------------------------
# Normalization / model formatting
# -----------------------------
def zscore_train_test(X_train, X_test, eps=1e-8):
    """
    Normalize using training-set statistics only.
    This avoids test-set leakage.
    """
    mean = X_train.mean(axis=(0, 2), keepdims=True)
    std = X_train.std(axis=(0, 2), keepdims=True)

    X_train_norm = (X_train - mean) / (std + eps)
    X_test_norm = (X_test - mean) / (std + eps)

    return X_train_norm, X_test_norm, mean, std


def add_convnet_channel_dim(X):
    """
    Converts:
      (trials, channels, time)

    to:
      (trials, 1, channels, time)

    Useful for EEGNet-style CNN input.
    """
    return X[:, np.newaxis, :, :]


# -----------------------------
# Official subject preprocessing
# -----------------------------
def preprocess_subject_official_split(data_dir, true_labels_dir, subject_id):
    """
    Uses:
      data_dir:
        AxxT.gdf, AxxE.gdf

      true_labels_dir:
        AxxT.mat, AxxE.mat

    Produces:
      train = T-session
      test  = E-session
    """
    subject_id = subject_id.upper()

    train_gdf = os.path.join(data_dir, f"{subject_id}T.gdf")
    test_gdf = os.path.join(data_dir, f"{subject_id}E.gdf")

    train_mat = os.path.join(true_labels_dir, f"{subject_id}T.mat")
    test_mat = os.path.join(true_labels_dir, f"{subject_id}E.mat")

    required_files = [train_gdf, test_gdf, train_mat, test_mat]

    for path in required_files:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing required file: {path}")

    print(f"\nProcessing {subject_id}")
    print(f"  Train GDF: {train_gdf}")
    print(f"  Train MAT: {train_mat}")
    print(f"  Test GDF : {test_gdf}")
    print(f"  Test MAT : {test_mat}")

    X_train, y_train, train_epochs = preprocess_gdf_with_mat(train_gdf, train_mat)
    X_test, y_test, test_epochs = preprocess_gdf_with_mat(test_gdf, test_mat)

    X_train, X_test, mean, std = zscore_train_test(X_train, X_test)

    subject_data = {
        # Conformer / Transformer format
        "X_train": X_train.astype(np.float32),
        "X_test": X_test.astype(np.float32),

        # Labels
        "y_train": y_train.astype(np.int64),
        "y_test": y_test.astype(np.int64),

        # EEGNet / CNN format
        "X_train_4d": add_convnet_channel_dim(X_train).astype(np.float32),
        "X_test_4d": add_convnet_channel_dim(X_test).astype(np.float32),

        # Normalization stats
        "mean": mean.astype(np.float32),
        "std": std.astype(np.float32),

        # Metadata
        "subject_id": subject_id,
        "sfreq": train_epochs.info["sfreq"],
        "ch_names": train_epochs.ch_names,
    }

    print("  Done.")
    print("  X_train:", subject_data["X_train"].shape)
    print("  X_test :", subject_data["X_test"].shape)
    print("  y_train:", subject_data["y_train"].shape)
    print("  y_test :", subject_data["y_test"].shape)
    print("  X_train_4d:", subject_data["X_train_4d"].shape)
    print("  X_test_4d :", subject_data["X_test_4d"].shape)

    return subject_data


# -----------------------------
# Save helper
# -----------------------------
def save_subject_npz(subject_data, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    subject_id = subject_data["subject_id"]
    out_path = os.path.join(out_dir, f"{subject_id}_preprocessed_official.npz")

    np.savez(
        out_path,
        X_train=subject_data["X_train"],
        X_test=subject_data["X_test"],
        y_train=subject_data["y_train"],
        y_test=subject_data["y_test"],
        X_train_4d=subject_data["X_train_4d"],
        X_test_4d=subject_data["X_test_4d"],
        mean=subject_data["mean"],
        std=subject_data["std"],
        subject_id=subject_id,
        sfreq=subject_data["sfreq"],
        ch_names=np.array(subject_data["ch_names"]),
    )

    print(f"  Saved: {out_path}")
    return out_path


# -----------------------------
# Process all available subjects
# -----------------------------
def find_subject_ids(data_dir, true_labels_dir):
    """
    Finds subjects that have:
      AxxT.gdf
      AxxE.gdf
      AxxT.mat
      AxxE.mat
    """
    subject_ids = []

    for fname in sorted(os.listdir(data_dir)):
        match = re.match(r"^(A\d{2})T\.gdf$", fname, re.IGNORECASE)

        if not match:
            continue

        subject_id = match.group(1).upper()

        required_files = [
            os.path.join(data_dir, f"{subject_id}T.gdf"),
            os.path.join(data_dir, f"{subject_id}E.gdf"),
            os.path.join(true_labels_dir, f"{subject_id}T.mat"),
            os.path.join(true_labels_dir, f"{subject_id}E.mat"),
        ]

        if all(os.path.exists(path) for path in required_files):
            subject_ids.append(subject_id)
        else:
            print(f"Skipping {subject_id}: missing one or more required files.")

    return subject_ids


def preprocess_all_subjects(data_dir, true_labels_dir, out_dir):
    subject_ids = find_subject_ids(data_dir, true_labels_dir)

    if not subject_ids:
        raise ValueError("No complete subject file sets found.")

    saved_paths = {}

    for subject_id in subject_ids:
        subject_data = preprocess_subject_official_split(
            data_dir=data_dir,
            true_labels_dir=true_labels_dir,
            subject_id=subject_id,
        )

        out_path = save_subject_npz(subject_data, out_dir)
        saved_paths[subject_id] = out_path

    return saved_paths


# -----------------------------
# Example usage
# -----------------------------
if __name__ == "__main__":
    data_dir = r"C:\Users\Grayson\comp690finalproject\BCICIV_2a_gdf"
    true_labels_dir = r"C:\Users\Grayson\comp690finalproject\true_labels"
    out_dir = r"C:\Users\Grayson\comp690finalproject\bci_iv_2a_npz"

    # Process one subject first
    # subject_data = preprocess_subject_official_split(
    #     data_dir=data_dir,
    #     true_labels_dir=true_labels_dir,
    #     subject_id="A01",
    # )

    # save_subject_npz(subject_data, out_dir)

    #To process all subjects, comment out the block above and uncomment this:
    preprocess_all_subjects(data_dir, true_labels_dir, out_dir)