import torch
import torch.nn as nn
import numpy as np
from losses.utils import stat_loss
from configs.division_config import (
    POS_WEIGHT,
    STAT_PATH,
)


class DivisionLoss(nn.Module):
    def __init__(
        self,
        pos_weight=POS_WEIGHT,
    ):
        super().__init__()
        # ===== BCE =====
        self.bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight]))

        # ===== 从文件读取统计信息 =====
        stats = np.load(STAT_PATH)
        self.register_buffer(
            "x_mean", torch.tensor(stats["x_mean"], dtype=torch.float32)
        )
        self.register_buffer(
            "y_mean", torch.tensor(stats["y_mean"], dtype=torch.float32)
        )
        self.register_buffer("x_min", torch.tensor(stats["x_min"], dtype=torch.float32))
        self.register_buffer("y_min", torch.tensor(stats["y_min"], dtype=torch.float32))
        self.register_buffer("x_max", torch.tensor(stats["x_max"], dtype=torch.float32))
        self.register_buffer("y_max", torch.tensor(stats["y_max"], dtype=torch.float32))
        self.register_buffer(
            "cross_mean", torch.tensor(stats["cross_mean"], dtype=torch.float32)
        )
        self.register_buffer(
            "cross_min", torch.tensor(stats["cross_min"], dtype=torch.float32)
        )
        self.register_buffer(
            "cross_max", torch.tensor(stats["cross_max"], dtype=torch.float32)
        )

    def forward(self, x_pred, y_pred, labels=None):
        # ===== BCE =====
        bce_loss = 0.0
        if labels is not None:
            x_gt = labels[:, 0]
            y_gt = labels[:, 1]
            bce_loss = self.bce(x_pred, x_gt) + self.bce(y_pred, y_gt)

        # ===== sigmoid概率 =====
        x_prob = torch.sigmoid(x_pred)
        y_prob = torch.sigmoid(y_pred)
        x_count = x_prob.sum(dim=1)
        y_count = y_prob.sum(dim=1)

        # ===== 扫描线数量统计约束 =====
        loss_count = stat_loss(
            x_count, self.x_mean, self.x_min, self.x_max
        ) + stat_loss(y_count, self.y_mean, self.y_min, self.y_max)

        # ===== 交叉数量点统计约束 =====
        pred_cross = x_count * y_count
        loss_cross = stat_loss(
            pred_cross, self.cross_mean, self.cross_min, self.cross_max
        )

        # ===== repulsion =====
        def repulsion(prob):
            coords = torch.arange(prob.shape[1], device=prob.device).float()
            dist = coords[None, :] - coords[:, None]
            dist = dist.abs()
            kernel = torch.exp(-(dist**2) / (2 * self.rep_sigma**2))
            kernel[dist > self.rep_max_dist] = 0
            kernel *= 1 - torch.eye(prob.shape[1], device=prob.device)
            p_i = prob.unsqueeze(2)
            p_j = prob.unsqueeze(1)
            rep = p_i * p_j * kernel
            return rep.mean()

        rep_x = repulsion(x_prob)
        rep_y = repulsion(y_prob)
        density_x = (x_count / x_prob.shape[1]).detach()
        density_y = (y_count / y_prob.shape[1]).detach()
        rep_loss = rep_x * density_x.mean() + rep_y * density_y.mean()

        # ===== 总 loss =====
        loss = (
            bce_loss
            + self.stat_weight * loss_count
            + self.cross_weight * loss_cross
            + self.rep_weight * rep_loss
        )
        return loss
