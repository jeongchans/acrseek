"""Loss functions for metric learning pipeline."""

import torch


def triplet_loss(
    anchors: torch.Tensor,
    positives: torch.Tensor,
    negatives: torch.Tensor,
    margin: float = 1.0,
) -> torch.Tensor:
    """Triplet margin loss: mean of max(0, d(a,p) - d(a,n) + margin)."""
    d_ap = torch.pairwise_distance(anchors, positives)
    d_an = torch.pairwise_distance(anchors, negatives)
    return torch.clamp(d_ap - d_an + margin, min=0.0).mean()


def focal_loss(
    probs: torch.Tensor,
    targets: torch.Tensor,
    gamma: float = 2.0,
    alpha: float = 0.25,
) -> torch.Tensor:
    """Focal loss for binary classification with class-imbalance handling.

    FL = -alpha_t * (1 - p_t)^gamma * log(p_t)
    """
    eps = 1e-7
    probs = probs.clamp(eps, 1.0 - eps)

    p_t = torch.where(targets == 1, probs, 1.0 - probs)
    alpha_t = torch.where(targets == 1, alpha, 1.0 - alpha)

    loss = -alpha_t * (1.0 - p_t).pow(gamma) * p_t.log()
    return loss.mean()


def combined_loss(
    l_triplet: torch.Tensor | None,
    l_focal: torch.Tensor,
    lam: float,
) -> torch.Tensor:
    """Weighted combination of triplet and focal loss."""
    if l_triplet is None:
        return l_focal
    return lam * l_triplet + (1.0 - lam) * l_focal
