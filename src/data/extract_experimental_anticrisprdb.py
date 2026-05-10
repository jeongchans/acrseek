#!/usr/bin/env python3
"""Extract experimental anti-CRISPR entries from anti-CRISPRdb dataset1.csv.

By default this keeps source labels used in prior experiments:
- Verified
- Verfied (legacy typo in source data)
- literature
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--output-fasta", type=Path, required=True)
    parser.add_argument("--report-json", type=Path, required=True)
    parser.add_argument(
        "--allowed-sources",
        nargs="+",
        default=["Verified", "Verfied", "literature"],
        help="Allowed source labels in dataset1.csv column index 8.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    allowed_sources = set(args.allowed_sources)

    df = pd.read_csv(args.input_csv, header=None, dtype=str)

    # Ensure expected columns exist even for malformed rows.
    for col in (0, 6, 8):
        if col not in df.columns:
            df[col] = pd.NA

    input_total = len(df)
    source_series = df[8].fillna("").str.strip()
    sequence_series = df[6].fillna("").str.strip()
    id_series = df[0].fillna("").str.strip()

    allowed_mask = source_series.isin(allowed_sources)
    non_empty_seq_mask = sequence_series != ""
    valid_mask = allowed_mask & non_empty_seq_mask

    filtered = df.loc[valid_mask, [0, 6]].copy()
    filtered[6] = filtered[6].astype(str).str.upper()

    records: list[SeqRecord] = [
        SeqRecord(Seq(seq), id=str(seq_id), description="")
        for seq_id, seq in filtered.itertuples(index=False, name=None)
    ]

    stats = {
        "input_total": int(input_total),
        "kept_total": int(len(records)),
        "removed_not_allowed_source": int((~allowed_mask).sum()),
        "removed_empty_sequence": int((allowed_mask & ~non_empty_seq_mask).sum()),
        "allowed_sources": sorted(allowed_sources),
    }

    args.output_fasta.parent.mkdir(parents=True, exist_ok=True)
    with args.output_fasta.open("w", encoding="utf-8") as handle:
        SeqIO.write(records, handle, "fasta")

    stats["kept_total"] = len(records)
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    with args.report_json.open("w", encoding="utf-8") as handle:
        json.dump(stats, handle, indent=2, sort_keys=True)
        handle.write("\n")


if __name__ == "__main__":
    main()
