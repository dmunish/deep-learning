"""Per-triple KGE losses (fixed across M2.3-M2.4 so only sampling/weighting varies)."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def nssa_loss(
    pos_score: torch.Tensor, neg_score: torch.Tensor, adv_temp: float = 1.0
) -> torch.Tensor:
    """Self-adversarial negative-sampling loss per positive: ``(B,)``.

    ``-log sigma(s+) - sum_i softmax(adv_temp * s-_i) * log sigma(-s-_i)`` with detached weights.
    """
    pos_term = F.softplus(-pos_score)
    w = torch.softmax(adv_temp * neg_score.detach(), dim=1)
    neg_term = (w * F.softplus(neg_score)).sum(dim=1)
    return pos_term + neg_term


def margin_loss(pos_score: torch.Tensor, neg_score: torch.Tensor, margin: float = 1.0) -> torch.Tensor:
    """Pairwise hinge loss per positive: ``(B,)``."""
    return F.relu(margin - pos_score[:, None] + neg_score).mean(dim=1)


def per_triple_loss(
    name: str, pos_score: torch.Tensor, neg_score: torch.Tensor, *, adv_temp: float, margin: float
) -> torch.Tensor:
    if name == "nssa":
        return nssa_loss(pos_score, neg_score, adv_temp)
    if name == "margin":
        return margin_loss(pos_score, neg_score, margin)
    raise ValueError(f"unknown loss {name!r}")
