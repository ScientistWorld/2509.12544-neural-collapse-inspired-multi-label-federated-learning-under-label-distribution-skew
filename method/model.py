from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import resnet18


def simplex_etf(num_classes: int, dim: int, generator: torch.Generator | None = None) -> torch.Tensor:
    """Fixed simplex ETF, Eq. (1): M = sqrt(C/(C-1)) U (I - 11^T / C); returns (C, d) unit rows."""
    eye = torch.eye(num_classes)
    centered = eye - torch.ones(num_classes, num_classes) / num_classes
    q, _ = torch.linalg.qr(torch.randn(dim, num_classes, generator=generator))
    matrix = math.sqrt(num_classes / (num_classes - 1)) * q @ centered
    return F.normalize(matrix.T, dim=1)


def sine_cosine_2d(height: int, width: int, dim: int) -> torch.Tensor:
    """Fixed 2D sine-cosine positional embedding (DETR style), shape (H*W, dim)."""
    if dim % 4 != 0:
        raise ValueError("positional dimension must be divisible by 4")
    half = dim // 2
    y = (torch.arange(height, dtype=torch.float32) + 1.0) / height * 2 * math.pi
    x = (torch.arange(width, dtype=torch.float32) + 1.0) / width * 2 * math.pi
    dim_t = 10000.0 ** (2 * (torch.arange(half) // 2).float() / half)
    pos_y = y[:, None] / dim_t  # (H, half)
    pos_x = x[:, None] / dim_t  # (W, half)
    pos_y = torch.stack((pos_y[:, 0::2].sin(), pos_y[:, 1::2].cos()), dim=2).flatten(1)
    pos_x = torch.stack((pos_x[:, 0::2].sin(), pos_x[:, 1::2].cos()), dim=2).flatten(1)
    grid = torch.cat(
        (pos_y[:, None, :].expand(height, width, half), pos_x[None, :, :].expand(height, width, half)), dim=-1
    )
    return grid.reshape(height * width, dim)


class ResNetSpatialEncoder(nn.Module):
    """ResNet-18 with a CIFAR stem (3x3 conv, stride 1, no max-pool); returns the
    layer4 feature map F in R^{d x H' x W'} (d = 512, 8 x 8 for 64 x 64 inputs)."""

    def __init__(self, embed_dim: int = 512):
        super().__init__()
        net = resnet18(weights=None)
        net.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        net.maxpool = nn.Identity()
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2, net.layer3, net.layer4)
        self.project = nn.Identity() if embed_dim == 512 else nn.Conv2d(512, embed_dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.project(self.stem(x))


class FedNCAML(nn.Module):
    """Encoder + LADM (4-head cross-attention with fixed ETF class queries) +
    fixed ETF classifier: logit_c = h_c^T m_c (Eqs. 3-9)."""

    def __init__(self, num_classes: int = 10, embed_dim: int = 512, heads: int = 4, etf_seed: int = 0):
        super().__init__()
        self.encoder = ResNetSpatialEncoder(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, heads, batch_first=True)
        gen = torch.Generator().manual_seed(etf_seed)
        self.register_buffer("etf", simplex_etf(num_classes, embed_dim, gen))
        self._pos_cache: dict[tuple[int, int, str, torch.dtype], torch.Tensor] = {}

    def _pos(self, height: int, width: int, dim: int, ref: torch.Tensor) -> torch.Tensor:
        key = (height, width, str(ref.device), ref.dtype)
        if key not in self._pos_cache:
            self._pos_cache[key] = sine_cosine_2d(height, width, dim).to(device=ref.device, dtype=ref.dtype)
        return self._pos_cache[key]

    def forward(self, x: torch.Tensor, return_features: bool = False):
        fmap = self.encoder(x)
        batch, dim, height, width = fmap.shape
        tokens = fmap.flatten(2).transpose(1, 2)
        tokens = tokens + self._pos(height, width, dim, tokens).unsqueeze(0)
        queries = self.etf.to(tokens.dtype).unsqueeze(0).expand(batch, -1, -1)
        features, _ = self.attn(queries, tokens, tokens, need_weights=False)
        logits = (features.float() * self.etf.unsqueeze(0)).sum(dim=-1)
        if return_features:
            return logits, features.float()
        return logits


class FedAvgMultiLabel(nn.Module):
    """Standard ResNet-18 multi-label classifier: global average pooling + linear head."""

    def __init__(self, num_classes: int = 10, embed_dim: int = 512):
        super().__init__()
        self.encoder = ResNetSpatialEncoder(embed_dim)
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, x: torch.Tensor, return_features: bool = False):
        pooled = self.encoder(x).mean(dim=(2, 3))
        logits = self.classifier(pooled).float()
        if return_features:
            return logits, pooled.float()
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
) -> torch.Tensor:
    """L_total = L_BCE + lambda1 L_Neg + lambda2 L_Pos (Eqs. 10-14), computed in fp32."""
    bce = F.binary_cross_entropy_with_logits(logits, labels)
    if lambda_neg == 0.0 and lambda_pos == 0.0:
        return bce
    sims = torch.einsum("bcd,rd->bcr", features, prototypes)  # h_ic^T m_r
    num_classes = labels.shape[1]
    total = bce
    if lambda_neg:
        probs = torch.sigmoid(sims)
        non_self = ~torch.eye(num_classes, dtype=torch.bool, device=labels.device).unsqueeze(0)
        negative = (labels < 0.5).unsqueeze(-1) & non_self
        active = negative & (probs > tau)
        # -log(1 - sigmoid(s)) = softplus(s)
        neg_terms = F.softplus(sims) * active.float()
        neg_den = negative.float().sum(dim=(1, 2)).clamp_min(1.0)  # |C_i^-| (C - 1)
        total = total + lambda_neg * (neg_terms.sum(dim=(1, 2)) / neg_den).mean()
    if lambda_pos:
        pos_mask = labels > 0.5
        log_probs = F.log_softmax(sims, dim=-1)
        diag = torch.diagonal(log_probs, dim1=1, dim2=2)  # log softmax_r at r = c
        pos_terms = -diag * pos_mask.float()
        pos_den = pos_mask.float().sum(dim=1).clamp_min(1.0)
        total = total + lambda_pos * (pos_terms.sum(dim=1) / pos_den).mean()
    return total
