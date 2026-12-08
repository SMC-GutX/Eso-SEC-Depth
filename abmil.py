import torch
from torch import nn


class AttentionPooling(nn.Module):
    def __init__(self, feature_dim: int, attention_dim: int):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(feature_dim, attention_dim),
            nn.Tanh(),
            nn.Identity(),
            nn.Linear(attention_dim, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        weights = self.attention(features).softmax(dim=0)
        return (weights * features).sum(dim=0)


class ABMIL(nn.Module):
    def __init__(self, feature_dim: int, attention_dim: int):
        super().__init__()
        self.pooling = AttentionPooling(feature_dim, attention_dim)
        self.classifier = nn.Sequential(
            nn.LayerNorm(feature_dim), nn.Identity(), nn.Linear(feature_dim, 2)
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pooling(features))
