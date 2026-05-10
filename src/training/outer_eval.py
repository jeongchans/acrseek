"""Outer loop: train on Train-Total with fixed HP, evaluate on Test."""

import argparse
import csv
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from src.training.dataset import load_embeddings, load_fold_ids
from src.training.metrics import evaluate, evaluate_at_threshold
from src.training.model import DistanceClassifier, ProjectionHead
from src.training.train import get_git_hash, train_run

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def infer_on_test(
    checkpoint_path: Path,
    test_fasta: Path,
    embeddings_pt: Path,
    input_dim: int,
    proj_dim: int,
    kappa_init: float,
    c_init: float,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
    """Load checkpoint and run inference on test data.

    Returns (probs, labels, seq_ids, distances).
    """
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)

    proj_head = ProjectionHead(input_dim, proj_dim).to(device)
    proj_head.load_state_dict(ckpt["proj_head"])
    proj_head.eval()

    dist_clf = DistanceClassifier(kappa_init, c_init).to(device)
    dist_clf.load_state_dict(ckpt["dist_clf"])
    dist_clf.eval()

    centroid = ckpt["centroid"].to(device)

    test_pos_ids, test_neg_ids = load_fold_ids(test_fasta)
    all_test_ids = test_pos_ids + test_neg_ids
    test_emb = load_embeddings(embeddings_pt, all_test_ids).to(device)

    with torch.no_grad():
        test_proj = proj_head(test_emb)
        test_dists = torch.pairwise_distance(
            test_proj, centroid.unsqueeze(0).expand_as(test_proj)
        )
        test_probs = dist_clf(test_dists)

    labels = np.array([1] * len(test_pos_ids) + [0] * len(test_neg_ids))
    return (
        test_probs.cpu().numpy(),
        labels,
        all_test_ids,
        test_dists.cpu().numpy(),
    )


def run_fold(
    fold_name: str,
    fold_cfg: dict,
    params: dict,
    embeddings_pt: str,
    inner_threshold: float,
    output_dir: Path,
    seed: int,
) -> dict:
    """Train on Train-Total and evaluate on Test for one fold."""
    fold_dir = output_dir / fold_name
    fold_dir.mkdir(parents=True, exist_ok=True)

    # --- Phase 1: Train on Train-Total ---
    train_cfg = {
        "input": {
            "train_fasta": fold_cfg["train_fasta"],
            "val_fasta": fold_cfg["val_fasta"],
            "embeddings_pt": embeddings_pt,
        },
        "params": params,
        "output": {
            "run_dir": str(fold_dir),
            "save_checkpoint": True,
        },
    }

    log.info("=== %s: Training on Train-Total ===", fold_name)
    t0 = time.time()
    train_run(train_cfg, seed)
    elapsed = time.time() - t0
    log.info("%s: Training done in %.1fs", fold_name, elapsed)

    # --- Phase 2: Evaluate on Test ---
    log.info("%s: Evaluating on Test", fold_name)
    device = torch.device(params["device"] if torch.cuda.is_available() else "cpu")

    probs, labels, seq_ids, dists = infer_on_test(
        checkpoint_path=fold_dir / "checkpoint.pt",
        test_fasta=Path(fold_cfg["test_fasta"]),
        embeddings_pt=Path(embeddings_pt),
        input_dim=params["input_dim"],
        proj_dim=params["proj_dim"],
        kappa_init=params["kappa_init"],
        c_init=params["c_init"],
        device=device,
    )

    # Threshold-free + oracle threshold metrics
    test_metrics = evaluate(probs, labels)
    # Inner loop fixed threshold metrics
    fixed_metrics = evaluate_at_threshold(probs, labels, inner_threshold)
    test_metrics.update(fixed_metrics)
    test_metrics["fold"] = fold_name

    # Save test metrics
    with open(fold_dir / "test_metrics.json", "w") as f:
        json.dump(test_metrics, f, indent=2)

    # Save test predictions
    with open(fold_dir / "test_preds.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["seq_id", "label", "prob", "distance"])
        for sid, lab, prob, dist_val in zip(seq_ids, labels, probs, dists):
            writer.writerow([sid, int(lab), f"{prob:.10g}", f"{dist_val:.10g}"])

    # Save resolved config
    with open(fold_dir / "config_resolved.yaml", "w") as f:
        yaml.dump(train_cfg, f, default_flow_style=False)

    log.info(
        "%s: Test AUPRC=%.4f AUROC=%.4f P@K=%.4f | "
        "oracle F1=%.4f | fixed(%.2f) F1=%.4f",
        fold_name,
        test_metrics["auprc"],
        test_metrics["auroc"],
        test_metrics["precision_at_k"],
        test_metrics["opt_f1"],
        inner_threshold,
        test_metrics["fixed_f1"],
    )

    return test_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Outer loop evaluation")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--folds",
        type=str,
        default=None,
        help="Comma-separated fold indices (0-based). Default: all.",
    )
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())

    top_params = cfg.get("params", {})
    folds = cfg["folds"]
    top_threshold = cfg.get("inner_threshold")
    embeddings_pt = cfg["input"]["embeddings_pt"]
    output_dir = Path(cfg["output"]["base_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save provenance
    with open(output_dir / "git_commit_hash.txt", "w") as f:
        f.write(get_git_hash() + "\n")

    if args.folds is not None:
        fold_indices = [int(x.strip()) for x in args.folds.split(",")]
    else:
        fold_indices = list(range(len(folds)))

    fold_names = [f"S{i + 1}" for i in range(len(folds))]
    all_results: list[dict] = []

    for fi in fold_indices:
        fold_cfg = folds[fi]
        fold_params = {**top_params, **fold_cfg.get("params", {})}
        fold_threshold = fold_cfg.get("inner_threshold", top_threshold)
        if fold_threshold is None:
            raise ValueError(f"No inner_threshold for fold {fold_names[fi]}")
        result = run_fold(
            fold_name=fold_names[fi],
            fold_cfg=fold_cfg,
            params=fold_params,
            embeddings_pt=embeddings_pt,
            inner_threshold=fold_threshold,
            output_dir=output_dir,
            seed=fold_params["seed"],
        )
        all_results.append(result)

    # Write global summary
    if all_results:
        summary_path = output_dir / "test_summary.csv"
        fieldnames = list(all_results[0].keys())
        with open(summary_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_results)

        auprcs = [r["auprc"] for r in all_results]
        log.info(
            "=== Summary: %d folds, Test AUPRC mean=%.4f ± %.4f ===",
            len(auprcs),
            np.mean(auprcs),
            np.std(auprcs),
        )

    log.info("Outer eval complete. Results in %s", output_dir)


if __name__ == "__main__":
    main()
