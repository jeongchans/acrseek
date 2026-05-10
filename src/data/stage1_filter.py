#!/usr/bin/env python3
"""Stage-1 filtering for anti-CRISPRdb (positive) and PHASTERdb (negative).

Filtering steps:
1) Length filter.
2) Canonical amino-acid filter.
3) Deduplication by record id and exact sequence.
4) Homolog removal on negatives via mmseqs2 search against positives.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord


def parse_fasta(path: Path) -> list[SeqRecord]:
    with path.open("r", encoding="utf-8") as handle:
        return list(SeqIO.parse(handle, "fasta"))


def write_fasta(records: list[SeqRecord], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        SeqIO.write(records, handle, "fasta")


def apply_quality_filters(
    records: list[SeqRecord],
    min_len: int,
    max_len: int,
    canonical: set[str],
) -> tuple[list[SeqRecord], dict[str, int]]:
    kept: list[SeqRecord] = []
    stats = {
        "input_total": len(records),
        "removed_too_short": 0,
        "removed_too_long": 0,
        "removed_non_canonical": 0,
        "kept_after_quality": 0,
    }

    for record in records:
        sequence = str(record.seq).upper()
        seq_len = len(sequence)
        if seq_len < min_len:
            stats["removed_too_short"] += 1
            continue
        if seq_len > max_len:
            stats["removed_too_long"] += 1
            continue
        if any(char not in canonical for char in sequence):
            stats["removed_non_canonical"] += 1
            continue
        record.seq = Seq(sequence)
        kept.append(record)

    stats["kept_after_quality"] = len(kept)
    return kept, stats


def deduplicate_records(
    records: list[SeqRecord],
) -> tuple[list[SeqRecord], dict[str, int]]:
    unique: list[SeqRecord] = []
    seen_ids: set[str] = set()
    seen_sequences: set[str] = set()
    stats = {
        "input_to_dedup": len(records),
        "removed_duplicate_id": 0,
        "removed_duplicate_sequence": 0,
        "kept_after_dedup": 0,
    }

    for record in records:
        if record.id in seen_ids:
            stats["removed_duplicate_id"] += 1
            continue

        sequence = str(record.seq)
        if sequence in seen_sequences:
            stats["removed_duplicate_sequence"] += 1
            continue

        seen_ids.add(record.id)
        seen_sequences.add(sequence)
        unique.append(record)

    stats["kept_after_dedup"] = len(unique)
    return unique, stats


def run_mmseqs_search(
    mmseqs_bin: str,
    query_fasta: Path,
    target_fasta: Path,
    result_tsv: Path,
    tmp_dir: Path,
    min_seq_id: float,
    coverage: float,
    cov_mode: int,
    threads: int,
) -> None:
    if shutil.which(mmseqs_bin) is None:
        raise RuntimeError(
            f"mmseqs2 executable not found: '{mmseqs_bin}'. "
            "Install mmseqs2 or update --mmseqs-bin."
        )

    result_tsv.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        mmseqs_bin,
        "easy-search",
        str(query_fasta),
        str(target_fasta),
        str(result_tsv),
        str(tmp_dir),
        "--min-seq-id",
        str(min_seq_id),
        "-c",
        str(coverage),
        "--cov-mode",
        str(cov_mode),
        "--threads",
        str(threads),
        "--format-output",
        "query,target,pident,alnlen,qcov,tcov,evalue,bits",
    ]
    subprocess.run(cmd, check=True)


def read_hit_query_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    hit_ids: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            hit_ids.add(line.split("\t", maxsplit=1)[0])
    return hit_ids


def write_lines(lines: list[str], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for line in lines:
            handle.write(line + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--positive-in", type=Path, required=True)
    parser.add_argument("--negative-in", type=Path, required=True)
    parser.add_argument("--positive-out", type=Path, required=True)
    parser.add_argument("--negative-out", type=Path, required=True)
    parser.add_argument("--report-json", type=Path, required=True)
    parser.add_argument("--removed-negative-ids-out", type=Path, required=True)
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--min-len", type=int, required=True)
    parser.add_argument("--max-len", type=int, required=True)
    parser.add_argument("--canonical-aa", type=str, required=True)
    parser.add_argument("--mmseqs-bin", type=str, default="mmseqs")
    parser.add_argument("--min-seq-id", type=float, default=0.4)
    parser.add_argument("--coverage", type=float, default=0.8)
    parser.add_argument("--cov-mode", type=int, default=0)
    parser.add_argument("--threads", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    canonical = set(args.canonical_aa)

    pos_raw = parse_fasta(args.positive_in)
    neg_raw = parse_fasta(args.negative_in)

    pos_filtered, pos_stats = apply_quality_filters(
        pos_raw, args.min_len, args.max_len, canonical
    )
    neg_filtered, neg_stats = apply_quality_filters(
        neg_raw, args.min_len, args.max_len, canonical
    )
    pos_dedup, pos_dedup_stats = deduplicate_records(pos_filtered)
    neg_dedup, neg_dedup_stats = deduplicate_records(neg_filtered)

    args.workdir.mkdir(parents=True, exist_ok=True)
    pos_prefilter = args.workdir / "positive_quality.fasta"
    neg_prefilter = args.workdir / "negative_quality.fasta"
    hits_tsv = args.workdir / "negative_vs_positive_hits.tsv"
    mmseqs_tmp = args.workdir / "mmseqs_tmp"

    write_fasta(pos_dedup, pos_prefilter)
    write_fasta(neg_dedup, neg_prefilter)

    run_mmseqs_search(
        mmseqs_bin=args.mmseqs_bin,
        query_fasta=neg_prefilter,
        target_fasta=pos_prefilter,
        result_tsv=hits_tsv,
        tmp_dir=mmseqs_tmp,
        min_seq_id=args.min_seq_id,
        coverage=args.coverage,
        cov_mode=args.cov_mode,
        threads=args.threads,
    )

    homolog_negative_ids = read_hit_query_ids(hits_tsv)
    neg_final = [record for record in neg_dedup if record.id not in homolog_negative_ids]

    write_fasta(pos_dedup, args.positive_out)
    write_fasta(neg_final, args.negative_out)
    write_lines(sorted(homolog_negative_ids), args.removed_negative_ids_out)

    report = {
        "parameters": {
            "min_len": args.min_len,
            "max_len": args.max_len,
            "canonical_aa": args.canonical_aa,
            "mmseqs_bin": args.mmseqs_bin,
            "min_seq_id": args.min_seq_id,
            "coverage": args.coverage,
            "cov_mode": args.cov_mode,
            "threads": args.threads,
        },
        "positive": {**pos_stats, **pos_dedup_stats},
        "negative": {
            **neg_stats,
            **neg_dedup_stats,
            "removed_homolog_to_positive": len(homolog_negative_ids),
            "kept_final": len(neg_final),
        },
    }
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    with args.report_json.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
        handle.write("\n")


if __name__ == "__main__":
    main()
