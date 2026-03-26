import os
import numpy as np
import torch
from tqdm import tqdm

INPUT_DIR = "data/dataset"
OUTPUT_DIR = "data/preprocessed"
os.makedirs(OUTPUT_DIR, exist_ok=True)

WIDTH = 64
BACK_COLOR = 0

files = [f for f in os.listdir(INPUT_DIR) if f.endswith(".npy")]

# 记录扫描X,Y方向上扫描线、拐点的统计量，包括平均值、最大值、最小值
x_count, x_min, x_max = 0, WIDTH, 0
y_count, y_min, y_max = 0, WIDTH, 0
corner_count, corner_min, corner_max = 0, WIDTH * WIDTH, 0
cross_count, cross_min, cross_max = 0, WIDTH * WIDTH, 0

for fname in tqdm(files):
    data = np.load(os.path.join(INPUT_DIR, fname))

    # 统一通道顺序
    if data.shape == (64, 64, 5):
        data = np.transpose(data, (2, 0, 1))
    data = data.astype(np.float32)

    # ===== boundary_mask =====
    target = data[0]
    boundary_mask = (target != BACK_COLOR).astype(np.float32)

    # ===== inner_mske =====
    target = data[3]
    inner_mask = (target != BACK_COLOR).astype(np.float32)

    # ===== corner_mask =====
    target = data[2]
    corner_mask = np.zeros_like(target, dtype=np.float32)

    for i in range(WIDTH - 1):
        for j in range(WIDTH - 1):
            arr = target[i : i + 2, j : j + 2] == BACK_COLOR
            arrsum = np.sum(arr)
            if arrsum not in (1, 3):
                continue
            if arrsum == 3:
                arr = ~arr
            offset = np.where(arr)
            offset = offset[0][0], offset[1][0]
            if target[i + offset[0], j + offset[1]] != BACK_COLOR:
                offset = 1 - offset[0], 1 - offset[1]
            corner_mask[i + offset[0], j + offset[1]] = 1

    # ===== x_label / y_label =====
    ys, xs = np.where(corner_mask > 0)
    x_label = np.zeros(WIDTH, dtype=np.float32)
    y_label = np.zeros(WIDTH, dtype=np.float32)
    x_label[np.unique(xs)] = 1
    y_label[np.unique(ys)] = 1

    # ===== wall_mask =====
    wall_mask = ((data[3] > 0) & (data[2] == BACK_COLOR)) & (data[4] == 0)
    wall_mask = wall_mask.astype(np.float32)

    # ===== 合并 masks =====
    masks = np.stack([boundary_mask, inner_mask, corner_mask, wall_mask], axis=0)

    # ===== 生成 edges 和 scores (与 WallDataset 一致) =====
    xs_idx = np.where(x_label == 1)[0]
    ys_idx = np.where(y_label == 1)[0]

    edges = []
    scores = []

    # 横向边
    for y in ys_idx:
        for i in range(len(xs_idx) - 1):
            x1, x2 = xs_idx[i], xs_idx[i + 1]
            segment = wall_mask[y, x1 + 1 : x2]
            score = segment.sum() / max(1, (x2 - x1 - 1))
            edges.append([x1, y, x2, y])
            scores.append(score)

    # 纵向边
    for x in xs_idx:
        for i in range(len(ys_idx) - 1):
            y1, y2 = ys_idx[i], ys_idx[i + 1]
            segment = wall_mask[y1 + 1 : y2, x]
            score = segment.sum() / max(1, (y2 - y1 - 1))
            edges.append([x, y1, x, y2])
            scores.append(score)

    edges = torch.tensor(edges, dtype=torch.float32)
    scores = torch.tensor(scores, dtype=torch.float32)

    # ===== 保存为 tensor =====
    save_path = os.path.join(OUTPUT_DIR, fname.replace(".npy", ".pt"))
    torch.save(
        {
            "masks": torch.from_numpy(masks),
            "labels": torch.from_numpy(np.stack([x_label, y_label], axis=0)),
            "edges": edges,
            "scores": scores,
        },
        save_path,
    )

    # 更新统计信息
    x_count += x_label.sum()
    y_count += y_label.sum()
    x_min = min(x_min, x_label.sum())
    y_min = min(y_min, y_label.sum())
    x_max = max(x_max, x_label.sum())
    y_max = max(y_max, y_label.sum())
    corner_count += corner_mask.sum()
    corner_min = min(corner_min, corner_mask.sum())
    corner_max = max(corner_max, corner_mask.sum())
    temp = x_label.sum() * y_label.sum()
    cross_count += temp
    cross_min = min(cross_min, temp)
    cross_max = max(cross_max, temp)

x_mean = x_count / len(files)
y_mean = y_count / len(files)
corner_mean = corner_count / len(files)
cross_mean = cross_count / len(files)

# 记录数据集统计信息到data目录下
with open("data/statistics.txt", "w") as f:
    f.write(f"x_mean: {x_mean}\n")
    f.write(f"y_mean: {y_mean}\n")
    f.write(f"x_min: {x_min}\n")
    f.write(f"y_min: {y_min}\n")
    f.write(f"x_max: {x_max}\n")
    f.write(f"y_max: {y_max}\n")
    f.write(f"corner_mean: {corner_mean}\n")
    f.write(f"corner_min: {corner_min}\n")
    f.write(f"corner_max: {corner_max}\n")
    f.write(f"cross_mean: {cross_mean}\n")
    f.write(f"cross_min: {cross_min}\n")
    f.write(f"cross_max: {cross_max}\n")

# 将上述统计信息记录为可以快速读取的数据
np.savez(
    "data/statistics.npz",
    x_mean=x_mean,
    y_mean=y_mean,
    x_min=x_min,
    y_min=y_min,
    x_max=x_max,
    y_max=y_max,
    corner_mean=corner_mean,
    corner_min=corner_min,
    corner_max=corner_max,
    cross_mean=cross_mean,
    cross_min=cross_min,
    cross_max=cross_max,
)
