import os
import numpy as np
import mne
from scipy.io import loadmat


data_dir = r"C:\Users\Grayson\comp690finalproject\BCICIV_2a_gdf"
mat_dir = r"C:\Users\Grayson\comp690finalproject\true_labels"


def load_mat_labels(mat_path):
    mat = loadmat(mat_path)

    if "classlabel" not in mat:
        raise ValueError(f"'classlabel' not found. Keys: {mat.keys()}")

    y = mat["classlabel"].squeeze().astype(int)

    # Convert 1–4 labels to 0–3 labels
    if y.min() == 1:
        y = y - 1

    return y


def extract_t_labels_from_gdf(gdf_path):
    raw = mne.io.read_raw_gdf(gdf_path, preload=True, verbose=False)
    events, event_id_map = mne.events_from_annotations(raw, verbose=False)

    trial_start_code = event_id_map["768"]

    class_map = {
        event_id_map["769"]: 0,  # left hand
        event_id_map["770"]: 1,  # right hand
        event_id_map["771"]: 2,  # feet
        event_id_map["772"]: 3,  # tongue
    }

    labels = []

    for i in range(len(events)):
        if events[i, 2] != trial_start_code:
            continue

        j = i + 1
        while j < len(events) and events[j, 2] != trial_start_code:
            code = events[j, 2]

            if code in class_map:
                labels.append(class_map[code])
                break

            j += 1

    return np.array(labels, dtype=int)


def count_eval_trials(gdf_path):
    raw = mne.io.read_raw_gdf(gdf_path, preload=True, verbose=False)
    events, event_id_map = mne.events_from_annotations(raw, verbose=False)

    # Evaluation files often use 783 for unknown class cue.
    if "783" in event_id_map:
        trial_code = event_id_map["783"]
    elif "768" in event_id_map:
        trial_code = event_id_map["768"]
    else:
        raise ValueError(f"No trial marker found. Event map: {event_id_map}")

    trial_events = events[events[:, 2] == trial_code]
    return len(trial_events), event_id_map


def print_label_summary(name, y):
    unique, counts = np.unique(y, return_counts=True)
    print(f"\n{name}")
    print("  shape:", y.shape)
    print("  labels:", unique)
    print("  counts:", dict(zip(unique, counts)))


def main():
    a01t_gdf = os.path.join(data_dir, "A01T.gdf")
    a01e_gdf = os.path.join(data_dir, "A01E.gdf")
    a01t_mat = os.path.join(mat_dir, "A01T.mat")
    a01e_mat = os.path.join(mat_dir, "A01E.mat")

    print("Checking A01T alignment...")
    t_gdf_labels = extract_t_labels_from_gdf(a01t_gdf)
    t_mat_labels = load_mat_labels(a01t_mat)

    print_label_summary("A01T GDF labels", t_gdf_labels)
    print_label_summary("A01T MAT labels", t_mat_labels)

    print("\nA01T exact match:", np.array_equal(t_gdf_labels, t_mat_labels))

    if not np.array_equal(t_gdf_labels, t_mat_labels):
        mismatches = np.where(t_gdf_labels != t_mat_labels)[0]
        print("  Number mismatches:", len(mismatches))
        print("  First mismatch indices:", mismatches[:20])
        print("  GDF first 20:", t_gdf_labels[:20])
        print("  MAT first 20:", t_mat_labels[:20])
    else:
        print("  A01T alignment verified.")

    print("\nChecking A01E trial/label count...")
    e_mat_labels = load_mat_labels(a01e_mat)
    e_trial_count, e_event_map = count_eval_trials(a01e_gdf)

    print_label_summary("A01E MAT labels", e_mat_labels)
    print("\nA01E event map:", e_event_map)
    print("A01E GDF trial count:", e_trial_count)
    print("A01E MAT label count:", len(e_mat_labels))

    if e_trial_count == len(e_mat_labels):
        print("  A01E trial/label count verified.")
    else:
        print("  A01E mismatch!")
        print(f"  Found {e_trial_count} GDF trials but {len(e_mat_labels)} MAT labels.")


if __name__ == "__main__":
    main()