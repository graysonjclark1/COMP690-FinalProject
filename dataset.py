import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class BCINPZDataset(Dataset):
    def __init__(self, npz_path, split="train", model_type="conformer"):
        """
        model_type:
          - "conformer" -> X shape: (trials, channels, time)
          - "eegnet"    -> X shape: (trials, 1, channels, time)
        """
        data = np.load(npz_path, allow_pickle=True)

        if split not in ["train", "test"]:
            raise ValueError("split must be 'train' or 'test'")

        if model_type == "conformer":
            x_key = f"X_{split}"
        elif model_type == "eegnet":
            x_key = f"X_{split}_4d"
        else:
            raise ValueError("model_type must be 'conformer' or 'eegnet'")

        y_key = f"y_{split}"

        self.X = torch.tensor(data[x_key], dtype=torch.float32)
        self.y = torch.tensor(data[y_key], dtype=torch.long)

        print(f"Loaded {split} data for {model_type}")
        print("  X:", self.X.shape)
        print("  y:", self.y.shape)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def make_bci_loaders(
    npz_path,
    model_type="conformer",
    batch_size=32,
    shuffle_train=True,
):
    train_dataset = BCINPZDataset(
        npz_path=npz_path,
        split="train",
        model_type=model_type,
    )

    test_dataset = BCINPZDataset(
        npz_path=npz_path,
        split="test",
        model_type=model_type,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=shuffle_train,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
    )

    return train_loader, test_loader