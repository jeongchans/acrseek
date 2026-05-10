#!/usr/bin/env python3
"""Split Si-Train-Total.fasta into Si-Train-Sub and Si-Val-Sub.

P40 sequences are split with family-stratified balancing (same greedy
bin-packing as K-fold generation).  N40 sequences are split randomly.
Both maintain the specified train:val ratio.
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
# I/O helpers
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
# Stratified train/val split
# ---------------------------------------------------------------------------

def stratified_train_val_assign(
    ids: list[str],
    families: list[str],
    val_fraction: float,
    seed: int,
) -> list[int]:
    """Assign 0 (train) or 1 (val) with family-stratified balancing.

    Uses greedy bin-packing: process families largest-first, round-robin
    members to the bin (train/val) with the largest deficit relative to
    target size.
    """
    rng = random.Random(seed)
    n = len(ids)
    target_val = round(n * val_fraction)
    target_train = n - target_val

    family_to_indices: dict[str, list[int]] = {}
    for idx, fam in enumerate(families):
        family_to_indices.setdefault(fam, []).append(idx)

    sorted_families = sorted(
        family_to_indices, key=lambda f: -len(family_to_indices[f])
    )

    bin_sizes = [0, 0]  # [train, val]
    targets = [target_train, target_val]
    assignments = [-1] * n

    for family in sorted_families:
        members = family_to_indices[family][:]
        rng.shuffle(members)

        for member_idx in members:
            # Assign to the bin with the lowest fill ratio (relative to target)
            b = min(range(2), key=lambda b: bin_sizes[b] / targets[b])
            assignments[member_idx] = b
            bin_sizes[b] += 1

    return assignments


def random_train_val_assign(
    ids: list[str],
    val_fraction: float,
    seed: int,
) -> list[int]:
    """Assign 0 (train) or 1 (val) randomly with balanced sizes."""
    rng = random.Random(seed)
    n = len(ids)
    target_val = round(n * val_fraction)

    indices = list(range(n))
    rng.shuffle(indices)

    assignments = [0] * n
    for rank, idx in enumerate(indices):
        assignments[idx] = 1 if rank < target_val else 0

    return assignments


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-total-fasta", type=Path, required=True)
    p.add_argument("--metadata-csv", type=Path, required=True)
    p.add_argument("--output-train", type=Path, required=True)
    p.add_argument("--output-val", type=Path, required=True)
    p.add_argument("--report-json", type=Path, required=True)
    p.add_argument("--val-fraction", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--fold-label", type=str, default="")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # --- Load data ---
    records = parse_fasta(args.train_total_fasta)
    family_map = load_family_map(args.metadata_csv)

    # Separate P40 and N40 by header pattern
    pos_records: list[SeqRecord] = []
    neg_records: list[SeqRecord] = []
    for r in records:
        if r.id.startswith("anti_CRISPR"):
            pos_records.append(r)
        else:
            neg_records.append(r)

    pos_ids = [r.id for r in pos_records]
    neg_ids = [r.id for r in neg_records]
    pos_families = [family_map.get(pid, "Unknown") for pid in pos_ids]

    print(f"[{args.fold_label}] P40: {len(pos_ids)}, N40: {len(neg_ids)}")

    # --- Assign train/val ---
    pos_assign = stratified_train_val_assign(
        pos_ids, pos_families, args.val_fraction, args.seed
    )
    neg_assign = random_train_val_assign(
        neg_ids, args.val_fraction, args.seed
    )

    # --- Collect records ---
    train_records: list[SeqRecord] = []
    val_records: list[SeqRecord] = []

    for r, a in zip(pos_records, pos_assign):
        (val_records if a == 1 else train_records).append(r)
    for r, a in zip(neg_records, neg_assign):
        (val_records if a == 1 else train_records).append(r)

    # --- Write outputs ---
    write_fasta(train_records, args.output_train)
    write_fasta(val_records, args.output_val)

    # --- Report ---
    pos_train = sum(1 for a in pos_assign if a == 0)
    pos_val = sum(1 for a in pos_assign if a == 1)
    neg_train = sum(1 for a in neg_assign if a == 0)
    neg_val = sum(1 for a in neg_assign if a == 1)

    # Family distribution per split
    train_families = Counter(
        f for f, a in zip(pos_families, pos_assign) if a == 0
    )
    val_families = Counter(
        f for f, a in zip(pos_families, pos_assign) if a == 1
    )

    report = {
        "fold": args.fold_label,
        "parameters": {
            "val_fraction": args.val_fraction,
            "seed": args.seed,
            "train_total_fasta": str(args.train_total_fasta),
        },
        "train": {
            "P40": pos_train,
            "N40": neg_train,
            "total": pos_train + neg_train,
            "families": len(train_families),
        },
        "val": {
            "P40": pos_val,
            "N40": neg_val,
            "total": pos_val + neg_val,
            "families": len(val_families),
        },
    }

    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    with args.report_json.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
        fh.write("\n")

    print(f"  Train: P40={pos_train}, N40={neg_train} ({pos_train + neg_train} total)")
    print(f"  Val:   P40={pos_val}, N40={neg_val} ({pos_val + neg_val} total)")
    print(f"  Train families: {len(train_families)}, Val families: {len(val_families)}")


if __name__ == "__main__":
    main()
