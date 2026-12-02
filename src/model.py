"""Siamese encoder for casing pairs (~80k parameters, the size the reference model used).

The published comparison is a small contrastive network beating Congruent Matching Cells
(mean peak ROC-AUC 0.892 vs 0.867 on NBIDE) at a fraction of the compute -- CMC needed 9+ days
on 48 CPUs for all NBIDE pairs. This encoder reproduces that scale, not that result.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class CasingEncoder(nn.Module):
    def __init__(self, width: int = 16, emb: int = 96):
        super().__init__()
        w = width
        self.net = nn.Sequential(
            nn.Conv2d(1, w, 3, padding=1), nn.BatchNorm2d(w), nn.Mish(inplace=True),
            nn.Conv2d(w, w * 2, 3, padding=1), nn.BatchNorm2d(w * 2), nn.Mish(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(w * 2, w * 2, 3, padding=1), nn.BatchNorm2d(w * 2), nn.Mish(inplace=True),
            nn.Conv2d(w * 2, w * 3, 3, padding=1), nn.BatchNorm2d(w * 3), nn.Mish(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(w * 3, w * 4, 3, padding=1), nn.BatchNorm2d(w * 4), nn.Mish(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.proj = nn.Linear(w * 4, emb)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.proj(self.net(x).flatten(1)), dim=-1)


def batch_hard_triplet_loss(emb: torch.Tensor, labels: torch.Tensor, margin: float = 0.4) -> torch.Tensor:
    """Hardest positive vs hardest negative per anchor.

    The informative negatives here are *same model, different firearm*: subclass similarity
    makes those pairs look like matches, and that is what the mining must target.
    """
    dist = 1.0 - emb @ emb.T
    same = labels[:, None] == labels[None, :]
    eye = torch.eye(len(labels), dtype=torch.bool, device=emb.device)
    pos, neg = same & ~eye, ~same
    if pos.sum() == 0 or neg.sum() == 0:
        return emb.sum() * 0.0
    hardest_pos = (dist * pos).masked_fill(~pos, -1e4).max(dim=1).values
    hardest_neg = dist.masked_fill(~neg, 1e4).min(dim=1).values
    return F.relu(hardest_pos - hardest_neg + margin).mean()


def build_model(cfg: dict) -> CasingEncoder:
    m = cfg.get("model", {})
    return CasingEncoder(width=int(m.get("width", 16)), emb=int(m.get("emb", 96)))


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
