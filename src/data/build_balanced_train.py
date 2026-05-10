#!/usr/bin/env python3
"""Build balanced 1:1 training dataset for one CV fold (AcrNET baseline).

For a given test fold Si, this script:
1. Removes negative leakage: PaCRISPR negatives matching N40-Si at >=40% identity.
2. Removes positive leakage: P-filt sequences matching P40-Si at >=90% identity.
3. Clusters remaining positives at adaptive cutoff to match negative count.
4. Produces Si-Train-Bal = {P-Si-Bal, N-Si-Bal} with 1:1 balance.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import shutil
import subprocess
from pathlib import Path

from Bio import SeqIO
from Bio.SeqRecord import SeqRecord

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# I/O helpers (same pattern as stage1_filter.py / cluster_seq_identity.py)
# ---------------------------------------------------------------------------


def parse_fasta(path: Path) -> list[SeqRecord]:
    with path.open("r", encoding="utf-8") as handle:
        return list(SeqIO.parse(handle, "fasta"))


def write_fasta(records: list[SeqRecord], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        SeqIO.write(records, handle, "fasta")


# ---------------------------------------------------------------------------
# mmseqs2 wrappers (adapted from stage1_filter.py and cluster_seq_identity.py)
# ---------------------------------------------------------------------------


def _check_mmseqs(mmseqs_bin: str) -> None:
    if shutil.which(mmseqs_bin) is None:
        raise RuntimeError(
            f"mmseqs2 executable not found: '{mmseqs_bin}'. "
            "Install mmseqs2 or update --mmseqs-bin."
        )


def run_mmseqs_search(
    *,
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
    _check_mmseqs(mmseqs_bin)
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
    _check_mmseqs(mmseqs_bin)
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
    valid_members = [mid for mid in member_ids if mid in seq_by_id]
    if not valid_members:
        raise RuntimeError(f"No valid members found for cluster rep={rep_id}")
    return sorted(
        valid_members,
        key=lambda mid: (-len(seq_by_id[mid].seq or ""), mid),
    )[0]


# ---------------------------------------------------------------------------
# Core logic
# ---------------------------------------------------------------------------


def build_negative_balanced(
    *,
    pacrispr_40_fasta: Path,
    test_neg_fasta: Path,
    output_fasta: Path,
    workdir: Path,
    mmseqs_bin: str,
    threads: int,
    leakage_id: float,
    leakage_coverage: float,
    leakage_cov_mode: int,
) -> dict:
    """Remove PaCRISPR negatives that match test-fold negatives (N40-Si)."""
    records = parse_fasta(pacrispr_40_fasta)
    logger.info("Negative pool: %d sequences from %s", len(records), pacrispr_40_fasta)

    hits_tsv = workdir / "neg_vs_test_neg_hits.tsv"
    mmseqs_tmp = workdir / "mmseqs_tmp_neg_leakage"

    run_mmseqs_search(
        mmseqs_bin=mmseqs_bin,
        query_fasta=pacrispr_40_fasta,
        target_fasta=test_neg_fasta,
        result_tsv=hits_tsv,
        tmp_dir=mmseqs_tmp,
        min_seq_id=leakage_id,
        coverage=leakage_coverage,
        cov_mode=leakage_cov_mode,
        threads=threads,
    )

    leakage_ids = read_hit_query_ids(hits_tsv)
    kept = [r for r in records if r.id not in leakage_ids]
    logger.info(
        "Negative leakage removal: %d removed, %d kept",
        len(leakage_ids),
        len(kept),
    )

    write_fasta(kept, output_fasta)
    return {
        "input_count": len(records),
        "removed_leakage": len(leakage_ids),
        "output_count": len(kept),
    }


def build_positive_balanced(
    *,
    p_filt_fasta: Path,
    test_pos_fasta: Path,
    target_count: int,
    output_fasta: Path,
    workdir: Path,
    mmseqs_bin: str,
    threads: int,
    leakage_id: float,
    leakage_coverage: float,
    leakage_cov_mode: int,
    cluster_id_candidates: list[float],
    cluster_coverage: float,
    cluster_cov_mode: int,
    representative_strategy: str,
    seed: int,
) -> dict:
    """Build balanced positive set from P-filt with leakage removal and clustering."""
    records = parse_fasta(p_filt_fasta)
    logger.info("Positive pool: %d sequences from %s", len(records), p_filt_fasta)

    # Step 1: remove test-fold leakage (>=90% identity to P40-Si)
    hits_tsv = workdir / "pos_vs_test_pos_hits.tsv"
    mmseqs_tmp = workdir / "mmseqs_tmp_pos_leakage"

    # Write P-filt to workdir so mmseqs doesn't conflict with other folds
    p_filt_work = workdir / "P-filt.fasta"
    write_fasta(records, p_filt_work)

    run_mmseqs_search(
        mmseqs_bin=mmseqs_bin,
        query_fasta=p_filt_work,
        target_fasta=test_pos_fasta,
        result_tsv=hits_tsv,
        tmp_dir=mmseqs_tmp,
        min_seq_id=leakage_id,
        coverage=leakage_coverage,
        cov_mode=leakage_cov_mode,
        threads=threads,
    )

    leakage_ids = read_hit_query_ids(hits_tsv)
    no_leak = [r for r in records if r.id not in leakage_ids]
    no_leak_by_id: dict[str, SeqRecord] = {r.id: r for r in no_leak if r.id is not None}
    logger.info(
        "Positive leakage removal: %d removed, %d kept",
        len(leakage_ids),
        len(no_leak),
    )

    # Step 2: cluster at candidate cutoffs and find best match for target_count
    no_leak_fasta = workdir / "P-filt-no-leak.fasta"
    write_fasta(no_leak, no_leak_fasta)

    best_cutoff: float | None = None
    best_reps: list[str] = []
    best_diff = float("inf")
    cutoff_results: dict[str, int] = {}

    for cutoff in sorted(cluster_id_candidates, reverse=True):
        cluster_work = workdir / f"cluster_{cutoff:.2f}"
        cluster_work.mkdir(parents=True, exist_ok=True)
        cluster_tsv = run_mmseqs_cluster(
            mmseqs_bin=mmseqs_bin,
            input_fasta=no_leak_fasta,
            cluster_prefix=cluster_work / "clustered",
            tmp_dir=cluster_work / "mmseqs_tmp",
            min_seq_id=cutoff,
            coverage=cluster_coverage,
            cov_mode=cluster_cov_mode,
            threads=threads,
        )
        clusters = read_clusters(cluster_tsv)
        rep_ids: list[str] = []
        for rep_id, member_ids in clusters.items():
            rep_ids.append(
                pick_rep_id(
                    rep_id=rep_id,
                    member_ids=member_ids,
                    seq_by_id=no_leak_by_id,
                    strategy=representative_strategy,
                )
            )
        n_reps = len(rep_ids)
        cutoff_results[f"{cutoff:.2f}"] = n_reps
        logger.info(
            "Cutoff %.2f -> %d representatives (target=%d)",
            cutoff,
            n_reps,
            target_count,
        )

        # Prefer cutoff where reps >= target_count, closest to target
        if n_reps >= target_count:
            diff = n_reps - target_count
            if diff < best_diff:
                best_diff = diff
                best_cutoff = cutoff
                best_reps = rep_ids

    # If no cutoff gave enough reps, use the one with most reps
    if best_cutoff is None:
        logger.warning(
            "No cutoff produced >= %d representatives. Using maximum available.",
            target_count,
        )
        max_cutoff = max(cutoff_results, key=lambda k: cutoff_results[k])
        best_cutoff = float(max_cutoff)
        # Re-run the best cutoff to get rep_ids
        cluster_work = workdir / f"cluster_{best_cutoff:.2f}"
        cluster_tsv = cluster_work / "clustered_cluster.tsv"
        clusters = read_clusters(cluster_tsv)
        best_reps = []
        for rep_id, member_ids in clusters.items():
            best_reps.append(
                pick_rep_id(
                    rep_id=rep_id,
                    member_ids=member_ids,
                    seq_by_id=no_leak_by_id,
                    strategy=representative_strategy,
                )
            )

    # Step 3: subsample if needed
    subsampled = False
    if len(best_reps) > target_count:
        rng = random.Random(seed)
        best_reps = sorted(best_reps)  # deterministic order before sampling
        best_reps = rng.sample(best_reps, target_count)
        subsampled = True

    selected_set = set(best_reps)
    selected_records = [r for r in no_leak if r.id in selected_set]
    write_fasta(selected_records, output_fasta)

    logger.info(
        "Positive balanced: cutoff=%.2f, reps=%d, final=%d (subsampled=%s)",
        best_cutoff,
        cutoff_results[f"{best_cutoff:.2f}"],
        len(selected_records),
        subsampled,
    )

    return {
        "input_count": len(records),
        "after_leakage_removal": len(no_leak),
        "leakage_removed": len(leakage_ids),
        "cutoff_search_results": cutoff_results,
        "selected_cutoff": best_cutoff,
        "cluster_representatives": cutoff_results[f"{best_cutoff:.2f}"],
        "subsampled": subsampled,
        "output_count": len(selected_records),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    # Input
    parser.add_argument("--p-filt-fasta", type=Path, required=True)
    parser.add_argument("--pacrispr-neg-40", type=Path, required=True)
    parser.add_argument("--test-pos-fasta", type=Path, required=True)
    parser.add_argument("--test-neg-fasta", type=Path, required=True)
    # Output
    parser.add_argument("--output-pos-bal", type=Path, required=True)
    parser.add_argument("--output-neg-bal", type=Path, required=True)
    parser.add_argument("--output-combined", type=Path, required=True)
    parser.add_argument("--report-json", type=Path, required=True)
    # Working directory
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--fold-label", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    # mmseqs
    parser.add_argument("--mmseqs-bin", type=str, default="mmseqs")
    parser.add_argument("--threads", type=int, default=1)
    # Negative params
    parser.add_argument("--neg-leakage-id", type=float, default=0.40)
    parser.add_argument("--neg-leakage-coverage", type=float, default=0.8)
    parser.add_argument("--neg-leakage-cov-mode", type=int, default=1)
    # Positive params
    parser.add_argument("--pos-leakage-id", type=float, default=0.90)
    parser.add_argument("--pos-leakage-coverage", type=float, default=0.8)
    parser.add_argument("--pos-leakage-cov-mode", type=int, default=1)
    parser.add_argument(
        "--pos-cluster-ids",
        type=str,
        default="0.70,0.75,0.80,0.85,0.90,0.95,0.99",
        help="Comma-separated candidate identity cutoffs for positive clustering",
    )
    parser.add_argument("--pos-cluster-coverage", type=float, default=0.8)
    parser.add_argument("--pos-cluster-cov-mode", type=int, default=1)
    parser.add_argument(
        "--pos-representative-strategy",
        type=str,
        default="longest",
        choices=["longest", "mmseqs_rep"],
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    args = parse_args()
    args.workdir.mkdir(parents=True, exist_ok=True)

    # 1. Build balanced negatives
    neg_stats = build_negative_balanced(
        pacrispr_40_fasta=args.pacrispr_neg_40,
        test_neg_fasta=args.test_neg_fasta,
        output_fasta=args.output_neg_bal,
        workdir=args.workdir / "negative",
        mmseqs_bin=args.mmseqs_bin,
        threads=args.threads,
        leakage_id=args.neg_leakage_id,
        leakage_coverage=args.neg_leakage_coverage,
        leakage_cov_mode=args.neg_leakage_cov_mode,
    )

    target_count = neg_stats["output_count"]
    logger.info("Target count for positive balancing: %d", target_count)

    # 2. Build balanced positives
    cluster_id_candidates = [float(x) for x in args.pos_cluster_ids.split(",")]
    pos_stats = build_positive_balanced(
        p_filt_fasta=args.p_filt_fasta,
        test_pos_fasta=args.test_pos_fasta,
        target_count=target_count,
        output_fasta=args.output_pos_bal,
        workdir=args.workdir / "positive",
        mmseqs_bin=args.mmseqs_bin,
        threads=args.threads,
        leakage_id=args.pos_leakage_id,
        leakage_coverage=args.pos_leakage_coverage,
        leakage_cov_mode=args.pos_leakage_cov_mode,
        cluster_id_candidates=cluster_id_candidates,
        cluster_coverage=args.pos_cluster_coverage,
        cluster_cov_mode=args.pos_cluster_cov_mode,
        representative_strategy=args.pos_representative_strategy,
        seed=args.seed,
    )

    # 3. Combine into balanced training set
    pos_records = parse_fasta(args.output_pos_bal)
    neg_records = parse_fasta(args.output_neg_bal)
    combined = pos_records + neg_records
    write_fasta(combined, args.output_combined)

    # 4. Write report
    report = {
        "fold": args.fold_label,
        "seed": args.seed,
        "negative": neg_stats,
        "positive": pos_stats,
        "combined": {
            "positive_count": len(pos_records),
            "negative_count": len(neg_records),
            "total_count": len(combined),
            "balance_ratio": (
                len(pos_records) / len(neg_records) if neg_records else None
            ),
        },
        "parameters": {
            "mmseqs_bin": args.mmseqs_bin,
            "threads": args.threads,
            "negative_leakage": {
                "min_seq_id": args.neg_leakage_id,
                "coverage": args.neg_leakage_coverage,
                "cov_mode": args.neg_leakage_cov_mode,
            },
            "positive_leakage": {
                "min_seq_id": args.pos_leakage_id,
                "coverage": args.pos_leakage_coverage,
                "cov_mode": args.pos_leakage_cov_mode,
            },
            "positive_clustering": {
                "candidates": cluster_id_candidates,
                "coverage": args.pos_cluster_coverage,
                "cov_mode": args.pos_cluster_cov_mode,
                "representative_strategy": args.pos_representative_strategy,
            },
        },
    }
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    with args.report_json.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
        handle.write("\n")

    logger.info(
        "Fold %s complete: %d positive + %d negative = %d total",
        args.fold_label,
        len(pos_records),
        len(neg_records),
        len(combined),
    )


if __name__ == "__main__":
    main()
