import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from datasets.hallfloorplan_full_dataset import HallFloorplan
from models.division_model import DivisionModel


def visualize(
    boundary, x_pred, y_pred, threshold=0.5, corner_mask=None, save_path="result.png"
):
    """
    boundary: (64,64)
    x_pred: (64,)
    y_pred: (64,)
    """

    H, W = boundary.shape
    img = np.stack([boundary] * 3, axis=-1)  # 灰度 → RGB
    # 白色背景
    img[img == 0] = 1.0

    # 画竖线（红色）
    for x in range(W):
        if x_pred[x] > threshold:
            img[:, x, 0] = 1.0  # R
            img[:, x, 1] = 0.0
            img[:, x, 2] = 0.0

    # 画横线（蓝色）
    for y in range(H):
        if y_pred[y] > threshold:
            img[y, :, 0] = 0.0
            img[y, :, 1] = 0.0
            img[y, :, 2] = 1.0

    # 画边界为黑
    img[boundary == 1] = 0.0

    # 标记corner为绿
    if corner_mask is not None:
        for y, x in zip(*np.where(corner_mask)):
            img[y, x, 0] = 0.0
            img[y, x, 1] = 1.0
            img[y, x, 2] = 0.0

    plt.imshow(img, interpolation="nearest")
    plt.axis("off")
    plt.savefig(save_path, dpi=200)
    plt.close()


def inference(
    model_path="checkpoints/division_model/main/best.pth",
    output_path="outputs/division/main",
    original=True,
):
    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        raise Exception("No GPU found")

    os.makedirs(output_path, exist_ok=True)

    # 加载模型
    model = DivisionModel().to(device)
    model.load_state_dict(torch.load(model_path))
    model.eval()

    # 数据
    dataset = HallFloorplan("data/preprocessed")

    for i in range(10):  # 可视化前10个
        masks, labels = dataset[i]  # masks: (3,H,W) boundary+inner
        H, W = masks.shape[1:]

        # 分别预测 x 和 y 方向
        x_pred = []
        y_pred = []

        # 遍历每条竖线 candidate
        for x in range(W):
            line_mask = torch.zeros((1, H, W), dtype=torch.float32)
            line_mask[:, :, x] = 1.0
            input_tensor = (
                torch.cat([masks[0:2], line_mask], dim=0).unsqueeze(0).to(device)
            )  # (1,3,H,W)
            with torch.no_grad():
                prob = model(input_tensor).item()
            x_pred.append(prob)

        # 遍历每条横线 candidate
        for y in range(H):
            line_mask = torch.zeros((1, H, W), dtype=torch.float32)
            line_mask[:, y, :] = 1.0
            input_tensor = (
                torch.cat([masks[0:2], line_mask], dim=0).unsqueeze(0).to(device)
            )
            with torch.no_grad():
                prob = model(input_tensor).item()
            y_pred.append(prob)

        x_pred = np.array(x_pred)
        y_pred = np.array(y_pred)

        # 原数据对照
        if original:
            visualize(
                masks[0].numpy(),
                labels[0].numpy(),
                labels[1].numpy(),
                threshold=0.5,
                corner_mask=masks[2],
                save_path=os.path.join(output_path, f"ori_{i}.png"),
            )

        # 可视化生成结果
        visualize(
            masks[0].numpy(),
            x_pred,
            y_pred,
            threshold=0.5,
            save_path=os.path.join(output_path, f"gen_{i}.png"),
        )


if __name__ == "__main__":
    inference()
