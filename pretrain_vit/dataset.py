"""Load the archived paired observations for dual-ViT pretraining."""

import numpy as np
import torch
from torch.utils.data import Dataset

from utils.dataset import _load_splits, _relative_image_path


class _PairedDataset(Dataset):
    def __init__(self, rows, data, gridsat_min_max, tigge_min_max):
        self.rows = rows
        self.gridsat_dir = data["gridsat"]
        self.tigge_dir = data["tigge"]
        self.gridsat_min, self.gridsat_max = gridsat_min_max[:, 0]
        self.tigge_min_max = tigge_min_max

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows.iloc[index]
        relative_path = _relative_image_path(row["PATH"])
        infrared = np.load(self.gridsat_dir / relative_path, allow_pickle=False)[:1]
        infrared = (infrared - self.gridsat_min) / (self.gridsat_max - self.gridsat_min)
        image = torch.tensor(infrared, dtype=torch.float32)

        # Cast TIGGE before arithmetic, then assign each normalized channel back to float32.
        tigge = np.load(self.tigge_dir / relative_path, allow_pickle=False).astype(np.float32)
        for channel in range(3):
            minimum, maximum = self.tigge_min_max[channel]
            tigge[channel] = (tigge[channel] - minimum) / (maximum - minimum)

        target = torch.tensor(float(row["WIND_SPEED"]), dtype=torch.float32).unsqueeze(0)
        return {"image": image, "tigge": tigge}, target


def load_datasets(data):
    """Return the training and validation datasets in their manifest order."""
    splits, _ = _load_splits(data["observations"], data["split_manifest"], use_text=False)
    gridsat_min_max = np.load(data["gridsat_min_max"], allow_pickle=False)
    tigge_min_max = np.load(data["tigge_min_max"], allow_pickle=False)
    return (
        _PairedDataset(splits["train"], data, gridsat_min_max, tigge_min_max),
        _PairedDataset(splits["validation"], data, gridsat_min_max, tigge_min_max),
    )
