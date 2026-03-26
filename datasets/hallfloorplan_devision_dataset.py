import os
import numpy as np
import torch
import sys
from tqdm import tqdm
from torch.utils.data import Dataset


class DevisionDataset(Dataset):
    def __init__(self, root_dir):
        self.files = [
            os.path.join(root_dir, f) for f in os.listdir(root_dir) if f.endswith(".pt")
        ]
        self.samples = []
        # 预先展开每个文件里的每条扫描线
        for f in tqdm(self.files, desc="Loading dataset", mininterval=5):
            item = torch.load(f)
            masks = item["masks"][0:2]  # boundary + inner
            labels = item["labels"]  # (2, W)
            H, W = masks.shape[1:]
            
            # x方向
            for i in range(labels.shape[1]):
                line_mask = torch.zeros((1, H, W), dtype=torch.float32)
                line_mask[:, :, i] = 1.0  # candidate line
                input_mask = torch.cat([masks, line_mask], dim=0)  # 3通道
                self.samples.append((input_mask, labels[0, i].float(), "x"))  # 'x'方向
            # y方向
            for i in range(labels.shape[1]):
                line_mask = torch.zeros((1, H, W), dtype=torch.float32)
                line_mask[:, i, :] = 1.0
                input_mask = torch.cat([masks, line_mask], dim=0)
                self.samples.append((input_mask, labels[1, i].float(), "y"))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx][0], self.samples[idx][1], self.samples[idx][2]
        # 返回: (3, H, W), label (0/1), direction
