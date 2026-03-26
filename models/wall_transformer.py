import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18


class WallRelationTransformer(nn.Module):
    def __init__(self, input_channels=2, embed_dim=128, nhead=4, num_layers=2):
        super().__init__()
        # backbone 提取 mask 特征
        self.backbone = resnet18(pretrained=False)
        self.backbone.conv1 = nn.Conv2d(
            input_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
        )
        self.backbone.fc = nn.Identity()  # 不使用 fc，输出 (B, 512)

        # 投影到 transformer embedding
        self.proj = nn.Linear(512, embed_dim)

        # transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=nhead, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # 输出矩阵 (edges / scores)
        self.edge_pred = nn.Linear(embed_dim, embed_dim)
        self.score_pred = nn.Linear(embed_dim, embed_dim)

    def forward(self, mask, labels):
        """
        mask: (B, 1, H, W)
        labels: (B, N) 这里 N 是 X/Y 方向的点数量
        """
        B = mask.size(0)
        N = labels.size(1)

        # backbone 提取特征
        feat = self.backbone(mask)  # (B, 512)
        feat = self.proj(feat)  # (B, embed_dim)

        # 生成点特征
        # labels -> embedding
        label_feat = labels.unsqueeze(-1) * feat.unsqueeze(1)  # (B, N, embed_dim)

        # transformer
        trans_feat = self.transformer(label_feat)  # (B, N, embed_dim)

        # 构建关系矩阵
        # outer product
        edge_matrix = torch.matmul(
            self.edge_pred(trans_feat), trans_feat.transpose(1, 2)
        )
        score_matrix = torch.sigmoid(
            torch.matmul(self.score_pred(trans_feat), trans_feat.transpose(1, 2))
        )

        return edge_matrix, score_matrix
