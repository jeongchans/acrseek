#!/usr/bin/env python3
"""Build balanced 1:1 dataset by subsampling negatives from Train-Sub or Val-Sub.

For a given input FASTA (Si-Train-Sub or Si-Val-Sub), this script:
1. Separates positive (anti_CRISPR prefix) and negative sequences.
2. Randomly subsamples negatives to match the positive count.
3. Produces a balanced 1:1 FASTA output.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path

from Bio import SeqIO
from Bio.SeqRecord import SeqRecord

logger = logging.getLogger(__name__)


def parse_fasta(path: Path) -> list[SeqRecord]:
    with path.open("r", encoding="utf-8") as handle:
        return list(SeqIO.parse(handle, "fasta"))


def write_fasta(records: list[SeqRecord], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        SeqIO.write(records, handle, "fasta")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-fasta", type=Path, required=True)
    parser.add_argument("--output-fasta", type=Path, required=True)
    parser.add_argument("--report-json", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fold-label", type=str, default="")
    parser.add_argument("--split-label", type=str, default="")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    args = parse_args()

    records = parse_fasta(args.input_fasta)

    pos_records: list[SeqRecord] = []
    neg_records: list[SeqRecord] = []
    for r in records:
        if r.id.startswith("anti_CRISPR"):
            pos_records.append(r)
        else:
            neg_records.append(r)

    n_pos = len(pos_records)
    n_neg = len(neg_records)
    logger.info(
        "[%s/%s] Input: %d positive, %d negative (%d total)",
        args.fold_label,
        args.split_label,
        n_pos,
        n_neg,
        len(records),
    )

    if n_neg <= n_pos:
        logger.warning(
            "Negatives (%d) <= positives (%d); keeping all negatives.",
            n_neg,
            n_pos,
        )
        sampled_neg = neg_records
    else:
        # Sort by ID for deterministic ordering before sampling
        neg_sorted = sorted(neg_records, key=lambda r: r.id)
        rng = random.Random(args.seed)
        sampled_neg = rng.sample(neg_sorted, n_pos)

    balanced = pos_records + sampled_neg
    write_fasta(balanced, args.output_fasta)

    logger.info(
        "[%s/%s] Output: %d positive + %d negative = %d total",
        args.fold_label,
        args.split_label,
        n_pos,
        len(sampled_neg),
        len(balanced),
    )

    # Report
    report = {
        "fold": args.fold_label,
        "split": args.split_label,
        "seed": args.seed,
        "input": {
            "positive_count": n_pos,
            "negative_count": n_neg,
            "total_count": len(records),
        },
        "output": {
            "positive_count": n_pos,
            "negative_count": len(sampled_neg),
            "total_count": len(balanced),
        },
        "negatives_removed": n_neg - len(sampled_neg),
    }
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    with args.report_json.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
        handle.write("\n")


if __name__ == "__main__":
    main()
