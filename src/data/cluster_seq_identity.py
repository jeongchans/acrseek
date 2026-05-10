#!/usr/bin/env python3
"""Cluster sequences by identity and keep one representative per cluster."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

from Bio import SeqIO
from Bio.SeqRecord import SeqRecord


def parse_fasta(path: Path) -> list[SeqRecord]:
    with path.open("r", encoding="utf-8") as handle:
        return list(SeqIO.parse(handle, "fasta"))


def write_fasta(records: list[SeqRecord], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        SeqIO.write(records, handle, "fasta")


def run_mmseqs_cluster(
    *,
    mmseqs_bin: str,
    input_fasta: Path,
    cluster_prefix: Path,
    tmp_dir: Path,
    min_seq_id: float,
    coverage: float,
    cov_mode: int,
    threads: int,
) -> Path:
    if shutil.which(mmseqs_bin) is None:
        raise RuntimeError(
            f"mmseqs2 executable not found: '{mmseqs_bin}'. "
            "Install mmseqs2 or update --mmseqs-bin."
        )

    cluster_prefix.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        mmseqs_bin,
        "easy-cluster",
        str(input_fasta),
        str(cluster_prefix),
        str(tmp_dir),
        "--min-seq-id",
        str(min_seq_id),
        "-c",
        str(coverage),
        "--cov-mode",
        str(cov_mode),
        "--threads",
        str(threads),
    ]
    subprocess.run(cmd, check=True)

    cluster_tsv = cluster_prefix.parent / f"{cluster_prefix.name}_cluster.tsv"
    if not cluster_tsv.exists():
        raise RuntimeError(f"Expected cluster file not found: {cluster_tsv}")
    return cluster_tsv


def read_clusters(cluster_tsv: Path) -> dict[str, list[str]]:
    clusters: dict[str, list[str]] = {}
    with cluster_tsv.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rep_id, member_id = line.split("\t", maxsplit=1)
            clusters.setdefault(rep_id, []).append(member_id)
    return clusters


def pick_rep_id(
    *,
    rep_id: str,
    member_ids: list[str],
    seq_by_id: dict[str, SeqRecord],
    strategy: str,
) -> str:
    if strategy == "mmseqs_rep":
        if rep_id not in seq_by_id:
            raise RuntimeError(f"Representative id missing in fasta: {rep_id}")
        return rep_id

    if strategy != "longest":
        raise ValueError(f"Unsupported strategy: {strategy}")

    valid_members = [member_id for member_id in member_ids if member_id in seq_by_id]
    if not valid_members:
        raise RuntimeError(f"No valid members found for cluster rep={rep_id}")

    return sorted(
        valid_members,
        key=lambda member_id: (-len(seq_by_id[member_id].seq), member_id),
    )[0]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-fasta", type=Path, required=True)
    parser.add_argument("--output-fasta", type=Path, required=True)
    parser.add_argument("--report-json", type=Path, required=True)
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--mmseqs-bin", type=str, default="mmseqs")
    parser.add_argument("--min-seq-id", type=float, default=0.4)
    parser.add_argument("--coverage", type=float, default=0.8)
    parser.add_argument("--cov-mode", type=int, default=1)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument(
        "--representative-strategy",
        type=str,
        default="longest",
        choices=["longest", "mmseqs_rep"],
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = parse_fasta(args.input_fasta)
    seq_by_id = {record.id: record for record in records}

    cluster_tsv = run_mmseqs_cluster(
        mmseqs_bin=args.mmseqs_bin,
        input_fasta=args.input_fasta,
        cluster_prefix=args.workdir / "clustered",
        tmp_dir=args.workdir / "mmseqs_tmp",
        min_seq_id=args.min_seq_id,
        coverage=args.coverage,
        cov_mode=args.cov_mode,
        threads=args.threads,
    )
    clusters = read_clusters(cluster_tsv)

    selected_ids: set[str] = set()
    for rep_id, member_ids in clusters.items():
        selected_ids.add(
            pick_rep_id(
                rep_id=rep_id,
                member_ids=member_ids,
                seq_by_id=seq_by_id,
                strategy=args.representative_strategy,
            )
        )

    selected_records = [record for record in records if record.id in selected_ids]
    write_fasta(selected_records, args.output_fasta)

    report = {
        "parameters": {
            "mmseqs_bin": args.mmseqs_bin,
            "min_seq_id": args.min_seq_id,
            "coverage": args.coverage,
            "cov_mode": args.cov_mode,
            "threads": args.threads,
            "representative_strategy": args.representative_strategy,
        },
        "counts": {
            "input_total": len(records),
            "cluster_total": len(clusters),
            "representative_total": len(selected_records),
        },
    }
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    with args.report_json.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
        handle.write("\n")


if __name__ == "__main__":
    main()
