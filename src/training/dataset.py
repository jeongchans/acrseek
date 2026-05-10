"""Data loading utilities for metric learning pipeline."""

from pathlib import Path
from random import Random

import torch


def load_fold_ids(fasta_path: Path) -> tuple[list[str], list[str]]:
    """Parse FASTA and split IDs into (positive, negative) lists.

    Positive: IDs starting with 'anti_CRISPR'
    Negative: all others (PROPHAGE_* etc.)
    """
    pos_ids: list[str] = []
    neg_ids: list[str] = []

    with open(fasta_path) as f:
        for line in f:
            if line.startswith(">"):
                seq_id = line[1:].strip().split()[0]
                if seq_id.startswith("anti_CRISPR"):
                    pos_ids.append(seq_id)
                else:
                    neg_ids.append(seq_id)

    return pos_ids, neg_ids


def load_embeddings(pt_path: Path, ids: list[str]) -> torch.Tensor:
    """Load embeddings for requested IDs, preserving order.

    Returns stacked tensor of shape (len(ids), embed_dim).
    Raises RuntimeError if any ID is missing.
    """
    all_emb: dict[str, torch.Tensor] = torch.load(pt_path, map_location="cpu", weights_only=True)

    missing = [i for i in ids if i not in all_emb]
    if missing:
        raise RuntimeError(f"Missing {len(missing)} IDs in embeddings: {missing[:5]}...")

    return torch.stack([all_emb[i] for i in ids])


def make_batches(
    pos_ids: list[str],
    neg_pool_ids: list[str],
    batch_pos: int,
    batch_neg: int,
    rng: Random,
) -> list[tuple[list[str], list[str]]]:
    """Create epoch batches: shuffled pos chunks paired with sampled negatives."""
    pos_shuffled = list(pos_ids)
    rng.shuffle(pos_shuffled)

    batches: list[tuple[list[str], list[str]]] = []
    for start in range(0, len(pos_shuffled), batch_pos):
        pos_chunk = pos_shuffled[start : start + batch_pos]
        # Pad last batch if needed
        if len(pos_chunk) < batch_pos and len(pos_ids) >= batch_pos:
            extra = rng.sample(pos_ids, batch_pos - len(pos_chunk))
            pos_chunk.extend(extra)

        neg_sample = rng.sample(neg_pool_ids, min(batch_neg, len(neg_pool_ids)))
        batches.append((pos_chunk, neg_sample))

    return batches
