from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import resnet18


def simplex_etf(num_classes: int, dim: int, device: torch.device | None = None) -> torch.Tensor:
    eye = torch.eye(num_classes, device=device)
    centered = eye - torch.ones(num_classes, num_classes, device=device) / num_classes
    q, _ = torch.linalg.qr(torch.randn(dim, num_classes, device=device))
    matrix = math.sqrt(num_classes / (num_classes - 1)) * q @ centered
    return F.normalize(matrix.T, dim=1)


def sine_cosine_2d(height: int, width: int, dim: int, device: torch.device) -> torch.Tensor:
    if dim % 4 != 0:
        raise ValueError("2D sine-cosine positional dimension must be divisible by 4")
    y, x = torch.meshgrid(
        torch.linspace(0, 1, height, device=device),
        torch.linspace(0, 1, width, device=device),
        indexing="ij",
    )
    omega = torch.arange(dim // 4, device=device).float()
    omega = 1.0 / (10000 ** (omega / max(1, dim // 4 - 1)))
    parts = [
        torch.sin(x.reshape(-1, 1) * omega),
        torch.cos(x.reshape(-1, 1) * omega),
        torch.sin(y.reshape(-1, 1) * omega),
        torch.cos(y.reshape(-1, 1) * omega),
    ]
    return torch.cat(parts, dim=1)


class ResNetSpatialEncoder(nn.Module):
    def __init__(self, embed_dim: int):
        super().__init__()
        net = resnet18(weights=None)
        net.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        net.maxpool = nn.Identity()
        self.stem = nn.Sequential(
            net.conv1,
            net.bn1,
            net.relu,
            net.maxpool,
            net.layer1,
            net.layer2,
            net.layer3,
            net.layer4,
        )
        self.project = nn.Conv2d(512, embed_dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.project(self.stem(x))


class FedNCAML(nn.Module):
    def __init__(self, num_classes: int = 10, embed_dim: int = 64, heads: int = 4):
        super().__init__()
        self.encoder = ResNetSpatialEncoder(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, heads, batch_first=True)
        self.norm = nn.LayerNorm(embed_dim)
        self.register_buffer("etf", simplex_etf(num_classes, embed_dim))

    def forward(self, x: torch.Tensor, return_features: bool = False):
        fmap = self.encoder(x)
        batch, dim, height, width = fmap.shape
        tokens = fmap.flatten(2).transpose(1, 2)
        pos = sine_cosine_2d(height, width, dim, tokens.device).unsqueeze(0)
        tokens = tokens + pos
        queries = self.etf.unsqueeze(0).expand(batch, -1, -1)
        features, attn_weights = self.attn(queries, tokens, tokens, need_weights=return_features)
        features = self.norm(features)
        logits = (features * self.etf.unsqueeze(0)).sum(dim=-1)
        if return_features:
            return logits, features, attn_weights
        return logits


class FedAvgMultiLabel(nn.Module):
    def __init__(self, num_classes: int = 10, embed_dim: int = 64):
        super().__init__()
        self.encoder = ResNetSpatialEncoder(embed_dim)
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, x: torch.Tensor, return_features: bool = False):
        fmap = self.encoder(x)
        pooled = fmap.mean(dim=(2, 3))
        logits = self.classifier(pooled)
        if return_features:
            return logits, pooled, None
        return logits


def fednca_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    features: torch.Tensor,
    prototypes: torch.Tensor,
    *,
    lambda_neg: float,
    lambda_pos: float,
    tau: float = 0.3,
) -> tuple[torch.Tensor, dict[str, float]]:
    bce = F.binary_cross_entropy_with_logits(logits, labels)
    sims = torch.einsum("bcd,rd->bcr", features, prototypes)
    probs = torch.sigmoid(sims)
    num_classes = labels.shape[1]
    non_self = ~torch.eye(num_classes, dtype=torch.bool, device=labels.device).unsqueeze(0)
    negative = (labels < 0.5).unsqueeze(-1) & non_self
    active = negative & (probs > tau)
    neg_terms = -torch.log(torch.clamp(1.0 - probs, min=1e-6)) * active.float()
    neg_den = negative.float().sum(dim=(1, 2)).clamp_min(1.0)
    neg = (neg_terms.sum(dim=(1, 2)) / neg_den).mean()

    pos_mask = labels > 0.5
    log_probs = F.log_softmax(sims, dim=-1)
    target = torch.arange(num_classes, device=labels.device).view(1, num_classes)
    pos_terms = -log_probs.gather(-1, target.expand(labels.shape[0], -1).unsqueeze(-1)).squeeze(-1)
    pos_terms = pos_terms * pos_mask.float()
    pos_den = pos_mask.float().sum(dim=1).clamp_min(1.0)
    pos = (pos_terms.sum(dim=1) / pos_den).mean()
    loss = bce + lambda_neg * neg + lambda_pos * pos
    return loss, {"bce": float(bce.detach().cpu()), "neg": float(neg.detach().cpu()), "pos": float(pos.detach().cpu())}
