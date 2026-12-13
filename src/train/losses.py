"""Segmentation losses on soft targets (anti-aliased masks).

    loss = BCE(logit, y) + (1 − soft Dice(σ(logit), y))     y ∈ [0, 1]

          predicted p = σ(logit)        target y (anti-aliased)
            ┌──────────┐                ┌──────────┐
            │  .----.  │    overlap     │  .----.  │    Dice = 2·Σ p·y / (Σ p + Σ y)
            │ (      ) │ ◄────────────► │ (      ) │
            └──────────┘                └──────────┘
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def bce_dice(logit: torch.Tensor, y: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    p = torch.sigmoid(logit)
    inter = (p * y).sum((1, 2, 3))
    dice = (2 * inter + eps) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + eps)
    return F.binary_cross_entropy_with_logits(logit, y) + (1 - dice).mean()
