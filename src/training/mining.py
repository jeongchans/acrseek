"""Hard-negative mining strategies for metric learning."""

import torch


def compute_centroid(pos_projections: torch.Tensor) -> torch.Tensor:
    """Compute L2-normalized centroid of positive projections."""
    centroid = pos_projections.mean(dim=0)
    return torch.nn.functional.normalize(centroid, dim=0)


def offline_mine_top_k(
    neg_projections: torch.Tensor,
    neg_ids: list[str],
    centroid: torch.Tensor,
    top_k: int,
) -> list[str]:
    """Return IDs of top_k negatives closest to the positive centroid."""
    dists = torch.cdist(neg_projections.unsqueeze(0), centroid.unsqueeze(0).unsqueeze(0))
    dists = dists.squeeze()  # (N_neg,)
    k = min(top_k, len(neg_ids))
    _, indices = torch.topk(dists, k, largest=False)
    return [neg_ids[i] for i in indices.tolist()]


def online_mine_semi_hard(
    anchor_proj: torch.Tensor,
    pos_projs: torch.Tensor,
    neg_projs: torch.Tensor,
    margin: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Mine semi-hard triplets from a batch.

    Semi-hard condition: d(a,p) < d(a,n) < d(a,p) + margin

    Returns (anchors, positives, negatives) tensors or None if no valid triplets.
    """
    n_pos = anchor_proj.shape[0]
    n_neg = neg_projs.shape[0]

    if n_pos == 0 or n_neg == 0:
        return None

    # d(a, p) for each anchor-positive pair: use all combos within positives
    # Each positive is its own anchor
    d_ap = torch.cdist(anchor_proj, pos_projs)  # (n_pos, n_pos)
    d_an = torch.cdist(anchor_proj, neg_projs)  # (n_pos, n_neg)

    anchors_list = []
    positives_list = []
    negatives_list = []

    for i in range(n_pos):
        for j in range(n_pos):
            if i == j:
                continue
            d_ij = d_ap[i, j]
            # Semi-hard negatives for this (anchor=i, positive=j) pair
            mask = (d_an[i] > d_ij) & (d_an[i] < d_ij + margin)
            valid_neg_indices = mask.nonzero(as_tuple=True)[0]
            if len(valid_neg_indices) > 0:
                # Pick the hardest semi-hard (closest to anchor)
                idx = valid_neg_indices[d_an[i, valid_neg_indices].argmin()]
                anchors_list.append(anchor_proj[i])
                positives_list.append(pos_projs[j])
                negatives_list.append(neg_projs[idx])

    if not anchors_list:
        return None

    return (
        torch.stack(anchors_list),
        torch.stack(positives_list),
        torch.stack(negatives_list),
    )
