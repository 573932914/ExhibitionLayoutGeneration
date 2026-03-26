import os
import numpy as np
import torch
from torch.utils.data import Dataset


class WallDataset(Dataset):
    def __init__(self, root_dir):
        self.files = [
            os.path.join(root_dir, f) for f in os.listdir(root_dir) if f.endswith(".pt")
        ]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        item = torch.load(self.files[idx])
        return (
            item["masks"][0:2],
            item["labels"],
            item["edges"],
            item["scores"],
        )
