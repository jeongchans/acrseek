"""Grid search orchestrator for hyperparameter tuning."""

import argparse
import csv
import itertools
import logging
import time
from pathlib import Path

import yaml

from src.training.train import get_git_hash, load_fold_data, train_run

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def build_grid(search_cfg: dict) -> list[dict]:
    """Build all HP combinations from search config."""
    keys = sorted(search_cfg.keys())
    values = [search_cfg[k] for k in keys]
    return [dict(zip(keys, combo)) for combo in itertools.product(*values)]


def smooth_series(values: list[float], window: int) -> list[float]:
    """Centered moving average with edge shrinkage."""
    n = len(values)
    half = window // 2
    smoothed = []
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        smoothed.append(sum(values[lo:hi]) / (hi - lo))
    return smoothed


def load_completed_trials(fold_summary_path: Path) -> set[int]:
    """Load trial indices already completed from fold_summary.csv."""
    if not fold_summary_path.exists():
        return set()
    completed: set[int] = set()
    with open(fold_summary_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            completed.add(int(row["trial_idx"]))
    return completed


def select_best(fold_summary_path: Path) -> dict:
    """Select best (HP, epoch) from fold_summary.csv.

    Primary: smoothed AUPRC (descending).
    Tie-break: val Precision@K (descending).
    """
    rows: list[dict] = []
    with open(fold_summary_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    if not rows:
        raise ValueError(f"No rows found in {fold_summary_path}")

    best = max(
        rows,
        key=lambda r: (float(r["smoothed_auprc"]), float(r["precision_at_k"])),
    )
    return best


def run_fold_search(
    fold_idx: int,
    fold_name: str,
    fold_cfg: dict,
    grid: list[dict],
    base_cfg: dict,
    smoothing_window: int,
    output_dir: Path,
    max_trials: int | None = None,
) -> Path:
    """Run grid search for a single fold.

    Returns path to fold_summary.csv.
    """
    import torch

    fold_dir = output_dir / fold_name
    fold_dir.mkdir(parents=True, exist_ok=True)
    fold_summary_path = fold_dir / "fold_summary.csv"

    # Resume support
    completed = load_completed_trials(fold_summary_path)
    log.info(
        "Fold %s: %d/%d trials already completed", fold_name, len(completed), len(grid)
    )

    # Preload data once per fold
    device = torch.device(
        base_cfg["fixed_params"]["device"] if torch.cuda.is_available() else "cpu"
    )

    # Build a temporary cfg to load fold data
    load_cfg = {
        "input": {
            "train_fasta": fold_cfg["train_fasta"],
            "val_fasta": fold_cfg["val_fasta"],
            "embeddings_pt": base_cfg["input"]["embeddings_pt"],
        },
    }
    log.info("Fold %s: loading embeddings...", fold_name)
    preloaded_data = load_fold_data(load_cfg, device)
    log.info("Fold %s: embeddings loaded", fold_name)

    # CSV header
    fieldnames = [
        "trial_idx",
        "lr",
        "proj_dim",
        "lambda_triplet",
        "triplet_margin",
        "epoch",
        "train_loss",
        "auprc",
        "smoothed_auprc",
        "auroc",
        "precision_at_k",
        "recall_at_k",
        "fpr_at_tpr95",
        "opt_threshold",
        "opt_f1",
        "opt_precision",
        "opt_recall",
        "opt_mcc",
        "kappa",
        "c",
    ]

    # Open in append mode for incremental writes
    write_header = (
        not fold_summary_path.exists() or fold_summary_path.stat().st_size == 0
    )
    summary_file = open(fold_summary_path, "a", newline="")
    writer = csv.DictWriter(summary_file, fieldnames=fieldnames)
    if write_header:
        writer.writeheader()
        summary_file.flush()

    trials_to_run = grid if max_trials is None else grid[:max_trials]

    for trial_idx, hp in enumerate(trials_to_run):
        if trial_idx in completed:
            log.info("Fold %s trial %03d: skipped (already done)", fold_name, trial_idx)
            continue

        trial_dir = fold_dir / f"trial_{trial_idx:03d}"
        trial_dir.mkdir(parents=True, exist_ok=True)

        # Build trial config
        trial_cfg = {
            "input": load_cfg["input"],
            "params": {
                **base_cfg["fixed_params"],
                **hp,
            },
            "output": {
                "run_dir": str(trial_dir),
                "save_checkpoint": False,
            },
        }

        # Save resolved config
        with open(trial_dir / "config_resolved.yaml", "w") as f:
            yaml.dump(trial_cfg, f, default_flow_style=False)

        log.info(
            "Fold %s trial %03d/%03d: lr=%.1e proj_dim=%d λ=%.1f margin=%.1f",
            fold_name,
            trial_idx,
            len(trials_to_run) - 1,
            hp["lr"],
            hp["proj_dim"],
            hp["lambda_triplet"],
            hp["triplet_margin"],
        )

        t0 = time.time()
        metrics_history = train_run(
            trial_cfg,
            seed=base_cfg["fixed_params"]["seed"],
            preloaded_data=preloaded_data,
        )
        elapsed = time.time() - t0
        log.info("Fold %s trial %03d done in %.1fs", fold_name, trial_idx, elapsed)

        # Compute smoothed AUPRC
        raw_auprcs = [m["auprc"] for m in metrics_history]
        smoothed_auprcs = smooth_series(raw_auprcs, smoothing_window)

        # Write all validation epochs to fold_summary
        for i, met in enumerate(metrics_history):
            row = {
                "trial_idx": trial_idx,
                "lr": hp["lr"],
                "proj_dim": hp["proj_dim"],
                "lambda_triplet": hp["lambda_triplet"],
                "triplet_margin": hp["triplet_margin"],
                "epoch": met["epoch"],
                "train_loss": f"{met['train_loss']:.6f}",
                "auprc": f"{met['auprc']:.6f}",
                "smoothed_auprc": f"{smoothed_auprcs[i]:.6f}",
                "auroc": f"{met['auroc']:.6f}",
                "precision_at_k": f"{met['precision_at_k']:.6f}",
                "recall_at_k": f"{met['recall_at_k']:.6f}",
                "fpr_at_tpr95": f"{met['fpr_at_tpr95']:.6f}",
                "opt_threshold": f"{met['opt_threshold']:.6f}",
                "opt_f1": f"{met['opt_f1']:.6f}",
                "opt_precision": f"{met['opt_precision']:.6f}",
                "opt_recall": f"{met['opt_recall']:.6f}",
                "opt_mcc": f"{met['opt_mcc']:.6f}",
                "kappa": f"{met['kappa']:.4f}",
                "c": f"{met['c']:.4f}",
            }
            writer.writerow(row)
        summary_file.flush()

    summary_file.close()

    # Select best and save
    best = select_best(fold_summary_path)
    best_config = {
        "fold": fold_name,
        "trial_idx": int(best["trial_idx"]),
        "epoch": int(best["epoch"]),
        "lr": float(best["lr"]),
        "proj_dim": int(best["proj_dim"]),
        "lambda_triplet": float(best["lambda_triplet"]),
        "triplet_margin": float(best["triplet_margin"]),
        "auprc": float(best["auprc"]),
        "smoothed_auprc": float(best["smoothed_auprc"]),
        "precision_at_k": float(best["precision_at_k"]),
        "opt_threshold": float(best["opt_threshold"]),
        "opt_f1": float(best["opt_f1"]),
        "opt_mcc": float(best["opt_mcc"]),
    }
    with open(fold_dir / "best_config.yaml", "w") as f:
        yaml.dump(best_config, f, default_flow_style=False)

    log.info(
        "Fold %s best: trial=%d epoch=%d AUPRC=%.4f (smooth=%.4f) P@K=%.4f"
        " | lr=%.1e d=%d λ=%.1f m=%.1f",
        fold_name,
        best_config["trial_idx"],
        best_config["epoch"],
        best_config["auprc"],
        best_config["smoothed_auprc"],
        best_config["precision_at_k"],
        best_config["lr"],
        best_config["proj_dim"],
        best_config["lambda_triplet"],
        best_config["triplet_margin"],
    )

    return fold_summary_path


def main() -> None:
    parser = argparse.ArgumentParser(description="HP grid search for metric learning")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--folds",
        type=str,
        default=None,
        help="Comma-separated fold indices (0-based), e.g. '0' or '0,1,2'. Default: all.",
    )
    parser.add_argument(
        "--max-trials",
        type=int,
        default=None,
        help="Limit number of trials per fold (for testing).",
    )
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())

    # Build grid (exclude non-HP keys from search section)
    search_cfg = {
        k: v for k, v in cfg["search"].items() if k != "smoothing_window"
    }
    smoothing_window = cfg["search"].get("smoothing_window", 5)
    grid = build_grid(search_cfg)
    log.info("Grid size: %d combinations", len(grid))

    # Determine folds to run
    folds = cfg["input"]["folds"]
    if args.folds is not None:
        fold_indices = [int(x.strip()) for x in args.folds.split(",")]
    else:
        fold_indices = list(range(len(folds)))

    output_dir = Path(cfg["output"]["base_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save git hash
    with open(output_dir / "git_commit_hash.txt", "w") as f:
        f.write(get_git_hash() + "\n")

    fold_names = [f"S{i + 1}" for i in range(len(folds))]
    fold_results: list[dict] = []

    for fi in fold_indices:
        fold_cfg = folds[fi]
        fold_name = fold_names[fi]
        log.info("=== Starting fold %s (index %d) ===", fold_name, fi)

        run_fold_search(
            fold_idx=fi,
            fold_name=fold_name,
            fold_cfg=fold_cfg,
            grid=grid,
            base_cfg=cfg,
            smoothing_window=smoothing_window,
            output_dir=output_dir,
            max_trials=args.max_trials,
        )

        # Collect best for global summary
        best_path = output_dir / fold_name / "best_config.yaml"
        if best_path.exists():
            fold_results.append(yaml.safe_load(best_path.read_text()))

    # Write global summary
    if fold_results:
        global_path = output_dir / "global_summary.csv"
        fieldnames = list(fold_results[0].keys())
        with open(global_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(fold_results)

        # Log summary stats
        auprcs = [r["smoothed_auprc"] for r in fold_results]
        import numpy as np

        log.info(
            "Global: %d folds, smoothed AUPRC mean=%.4f ± %.4f",
            len(auprcs),
            np.mean(auprcs),
            np.std(auprcs),
        )

    log.info("HP search complete. Results in %s", output_dir)


if __name__ == "__main__":
    main()
