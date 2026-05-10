#!/usr/bin/env python3
"""Generate family-stratified K-fold splits for P40 and random splits for N40.

P40 sequences are assigned to folds so that each Acr family's members are
distributed as evenly as possible across folds.  N40 sequences are randomly
assigned with balanced fold sizes.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import pandas as pd
from Bio import SeqIO
from Bio.SeqRecord import SeqRecord


# ---------------------------------------------------------------------------
# I/O helpers (reuse conventions from cluster_seq_identity.py)
# ---------------------------------------------------------------------------

def parse_fasta(path: Path) -> list[SeqRecord]:
    with path.open("r", encoding="utf-8") as handle:
        return list(SeqIO.parse(handle, "fasta"))


def write_fasta(records: list[SeqRecord], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        SeqIO.write(records, handle, "fasta")


# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------

def load_family_map(csv_path: Path) -> dict[str, str]:
    """Return {acr_id: family} from anti-CRISPRdb dataset1.csv."""
    df = pd.read_csv(csv_path, header=None, dtype=str)
    mapping: dict[str, str] = {}
    for _, row in df.iterrows():
        acr_id = str(row[0]).strip()
        family = str(row[2]).strip() if pd.notna(row[2]) else "Unknown"
        mapping[acr_id] = family
    return mapping


# ---------------------------------------------------------------------------
# Stratified split
# ---------------------------------------------------------------------------

def stratified_kfold_assign(
    ids: list[str],
    families: list[str],
    n_folds: int,
    seed: int,
) -> list[int]:
    """Assign fold indices with family-stratified balancing.

    Algorithm
    ---------
    1. Group IDs by family.
    2. Process families from largest to smallest.
    3. For each family, shuffle its members and distribute them round-robin
       across folds, starting from the fold with the fewest current members.
    """
    rng = random.Random(seed)

    family_to_indices: dict[str, list[int]] = {}
    for idx, fam in enumerate(families):
        family_to_indices.setdefault(fam, []).append(idx)

    sorted_families = sorted(
        family_to_indices, key=lambda f: -len(family_to_indices[f])
    )

    fold_sizes = [0] * n_folds
    assignments = [-1] * len(ids)

    for family in sorted_families:
        members = family_to_indices[family][:]
        rng.shuffle(members)

        # Determine fold order: smallest fold first
        fold_order = sorted(range(n_folds), key=lambda f: fold_sizes[f])

        for i, member_idx in enumerate(members):
            fold = fold_order[i % n_folds]
            assignments[member_idx] = fold
            fold_sizes[fold] += 1

    return assignments


def random_kfold_assign(
    ids: list[str],
    n_folds: int,
    seed: int,
) -> list[int]:
    """Assign fold indices randomly with balanced sizes."""
    rng = random.Random(seed)
    indices = list(range(len(ids)))
    rng.shuffle(indices)
    assignments = [0] * len(ids)
    for rank, idx in enumerate(indices):
        assignments[idx] = rank % n_folds
    return assignments


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def compute_fold_stats(
    ids: list[str],
    assignments: list[int],
    n_folds: int,
    families: list[str] | None = None,
) -> dict:
    fold_counts = Counter(assignments)
    stats: dict = {
        "total": len(ids),
        "fold_sizes": {f"S{f + 1}": fold_counts[f] for f in range(n_folds)},
    }
    if families is not None:
        per_fold_families: dict[int, Counter[str]] = {
            f: Counter() for f in range(n_folds)
        }
        for fam, fold in zip(families, assignments):
            per_fold_families[fold][fam] += 1

        stats["families_per_fold"] = {
            f"S{f + 1}": len(per_fold_families[f]) for f in range(n_folds)
        }
        stats["total_families"] = len(set(families))
    return stats


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--positive-fasta", type=Path, required=True)
    p.add_argument("--negative-fasta", type=Path, required=True)
    p.add_argument("--metadata-csv", type=Path, required=True)
    p.add_argument("--splits-dir", type=Path, required=True)
    p.add_argument("--report-json", type=Path, required=True)
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    splits_dir: Path = args.splits_dir
    splits_dir.mkdir(parents=True, exist_ok=True)

    # --- Load data ---
    pos_records = parse_fasta(args.positive_fasta)
    neg_records = parse_fasta(args.negative_fasta)
    family_map = load_family_map(args.metadata_csv)

    pos_ids = [r.id for r in pos_records]
    neg_ids = [r.id for r in neg_records]

    # Map P40 IDs to families
    pos_families = [family_map.get(pid, "Unknown") for pid in pos_ids]
    unmapped = sum(1 for f in pos_families if f == "Unknown")
    if unmapped > 0:
        print(f"WARNING: {unmapped}/{len(pos_ids)} P40 IDs not found in metadata")

    # --- Assign folds ---
    pos_folds = stratified_kfold_assign(
        pos_ids, pos_families, args.n_folds, args.seed
    )
    neg_folds = random_kfold_assign(neg_ids, args.n_folds, args.seed)

    # --- Write per-fold FASTA files ---
    for fold in range(args.n_folds):
        tag = f"S{fold + 1}"

        pos_fold_records = [r for r, f in zip(pos_records, pos_folds) if f == fold]
        write_fasta(pos_fold_records, splits_dir / f"P40-{tag}.fasta")

        neg_fold_records = [r for r, f in zip(neg_records, neg_folds) if f == fold]
        write_fasta(neg_fold_records, splits_dir / f"N40-{tag}.fasta")

    # --- Write fold assignment metadata ---
    fold_assignments = {
        "positive": {pid: f"S{fold + 1}" for pid, fold in zip(pos_ids, pos_folds)},
        "negative": {nid: f"S{fold + 1}" for nid, fold in zip(neg_ids, neg_folds)},
    }
    meta_path = splits_dir / "fold_assignments.json"
    with meta_path.open("w", encoding="utf-8") as fh:
        json.dump(fold_assignments, fh, indent=2)
        fh.write("\n")

    # --- Report ---
    pos_stats = compute_fold_stats(pos_ids, pos_folds, args.n_folds, pos_families)
    neg_stats = compute_fold_stats(neg_ids, neg_folds, args.n_folds)

    report = {
        "parameters": {
            "n_folds": args.n_folds,
            "seed": args.seed,
            "positive_fasta": str(args.positive_fasta),
            "negative_fasta": str(args.negative_fasta),
        },
        "positive": pos_stats,
        "negative": neg_stats,
    }
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    with args.report_json.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
        fh.write("\n")

    # --- Summary ---
    print(f"P40: {len(pos_ids)} sequences, {pos_stats['total_families']} families")
    print(f"  Fold sizes: {pos_stats['fold_sizes']}")
    print(f"  Families per fold: {pos_stats['families_per_fold']}")
    print(f"N40: {len(neg_ids)} sequences")
    print(f"  Fold sizes: {neg_stats['fold_sizes']}")
    print(f"Output: {splits_dir}")


if __name__ == "__main__":
    main()
