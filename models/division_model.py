import torch
import torch.nn as nn
import torchvision.models as models


class DivisionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = models.resnet18(weights=None)
        self.backbone.conv1 = nn.Conv2d(
            3, 64, kernel_size=7, stride=2, padding=3, bias=False
        )  # boundary + inner + line_mask
        self.backbone.fc = nn.Identity()
        self.head = nn.Linear(512, 1)  # 输出单个概率

    def forward(self, x):
        feat = self.backbone(x)
        out = torch.sigmoid(self.head(feat))  # 二分类概率
        return out