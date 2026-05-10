"""Main training entrypoint for metric learning pipeline."""

import argparse
import csv
import json
import logging
import math
import random
import shutil
import subprocess
from pathlib import Path

import numpy as np
import torch
import yaml

from src.training.dataset import load_embeddings, load_fold_ids, make_batches
from src.training.loss import combined_loss, focal_loss, triplet_loss
from src.training.metrics import evaluate
from src.training.mining import (
    compute_centroid,
    offline_mine_top_k,
    online_mine_semi_hard,
)
from src.training.model import DistanceClassifier, ProjectionHead

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_git_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def build_id_to_idx(ids: list[str]) -> dict[str, int]:
    return {sid: i for i, sid in enumerate(ids)}


def load_fold_data(
    cfg: dict,
    device: torch.device,
) -> dict:
    """Load embeddings and fold IDs. Returns a preloaded_data dict."""
    train_pos_ids, train_neg_ids = load_fold_ids(Path(cfg["input"]["train_fasta"]))
    val_pos_ids, val_neg_ids = load_fold_ids(Path(cfg["input"]["val_fasta"]))

    all_train_ids = train_pos_ids + train_neg_ids
    all_val_ids = val_pos_ids + val_neg_ids

    emb_path = Path(cfg["input"]["embeddings_pt"])
    train_emb = load_embeddings(emb_path, all_train_ids).to(device)
    val_emb = load_embeddings(emb_path, all_val_ids).to(device)

    return {
        "train_emb": train_emb,
        "val_emb": val_emb,
        "train_pos_ids": train_pos_ids,
        "train_neg_ids": train_neg_ids,
        "val_pos_ids": val_pos_ids,
        "val_neg_ids": val_neg_ids,
    }


def train_run(
    cfg: dict,
    seed: int,
    preloaded_data: dict | None = None,
) -> list[dict]:
    """Run training and return metrics_history (list of dicts).

    Args:
        cfg: Config dict with keys 'input', 'params', 'output'.
        seed: Random seed.
        preloaded_data: If provided, reuse embeddings/IDs instead of loading.
            Keys: train_emb, val_emb, train_pos_ids, train_neg_ids,
                  val_pos_ids, val_neg_ids.

    Returns:
        List of metric dicts (one per validation epoch).
    """
    p = cfg["params"]
    set_seed(seed)
    rng = random.Random(seed)

    device = torch.device(p["device"] if torch.cuda.is_available() else "cpu")
    log.info("Device: %s", device)

    # --- Load data ---
    if preloaded_data is not None:
        train_emb = preloaded_data["train_emb"]
        val_emb = preloaded_data["val_emb"]
        train_pos_ids = preloaded_data["train_pos_ids"]
        train_neg_ids = preloaded_data["train_neg_ids"]
        val_pos_ids = preloaded_data["val_pos_ids"]
        val_neg_ids = preloaded_data["val_neg_ids"]
    else:
        data = load_fold_data(cfg, device)
        train_emb = data["train_emb"]
        val_emb = data["val_emb"]
        train_pos_ids = data["train_pos_ids"]
        train_neg_ids = data["train_neg_ids"]
        val_pos_ids = data["val_pos_ids"]
        val_neg_ids = data["val_neg_ids"]

    log.info(
        "Train: %d pos, %d neg | Val: %d pos, %d neg",
        len(train_pos_ids),
        len(train_neg_ids),
        len(val_pos_ids),
        len(val_neg_ids),
    )

    all_train_ids = train_pos_ids + train_neg_ids
    all_val_ids = val_pos_ids + val_neg_ids
    train_id2idx = build_id_to_idx(all_train_ids)

    n_train_pos = len(train_pos_ids)
    n_val_pos = len(val_pos_ids)

    # --- Build model ---
    proj_head = ProjectionHead(p["input_dim"], p["proj_dim"]).to(device)
    dist_clf = DistanceClassifier(p["kappa_init"], p["c_init"]).to(device)

    optimizer = torch.optim.AdamW(
        list(proj_head.parameters()) + list(dist_clf.parameters()),
        lr=p["lr"],
        weight_decay=p["weight_decay"],
    )

    epoch_metrics_log: list[dict] = []

    # Compute offline top-K from multiplier
    n_batches_per_epoch = math.ceil(len(train_pos_ids) / p["batch_pos"])
    offline_top_k = n_batches_per_epoch * p["batch_neg"] * p["offline_top_k_multiplier"]
    offline_top_k = min(offline_top_k, len(train_neg_ids))
    log.info(
        "Offline top-K: %d (multiplier=%d)",
        offline_top_k,
        p["offline_top_k_multiplier"],
    )

    # --- Training loop ---
    for epoch in range(1, p["n_epochs"] + 1):
        proj_head.eval()
        with torch.no_grad():
            all_proj = proj_head(train_emb)
        pos_proj = all_proj[:n_train_pos]
        neg_proj = all_proj[n_train_pos:]

        centroid = compute_centroid(pos_proj)

        mined_neg_ids = offline_mine_top_k(
            neg_proj, train_neg_ids, centroid, offline_top_k
        )

        batches = make_batches(
            train_pos_ids, mined_neg_ids, p["batch_pos"], p["batch_neg"], rng
        )

        proj_head.train()
        dist_clf.train()
        epoch_loss = 0.0
        n_batches = 0

        for pos_batch_ids, neg_batch_ids in batches:
            pos_idx = torch.tensor(
                [train_id2idx[i] for i in pos_batch_ids], device=device
            )
            neg_idx = torch.tensor(
                [train_id2idx[i] for i in neg_batch_ids], device=device
            )

            pos_emb_batch = train_emb[pos_idx]
            neg_emb_batch = train_emb[neg_idx]

            pos_z = proj_head(pos_emb_batch)
            neg_z = proj_head(neg_emb_batch)

            mined = online_mine_semi_hard(pos_z, pos_z, neg_z, p["triplet_margin"])
            if mined is not None:
                a, po, ne = mined
                l_tri = triplet_loss(a, po, ne, p["triplet_margin"])
            else:
                l_tri = None

            all_z = torch.cat([pos_z, neg_z], dim=0)
            dists = torch.pairwise_distance(
                all_z, centroid.unsqueeze(0).expand_as(all_z)
            )
            probs = dist_clf(dists)
            targets = torch.cat(
                [
                    torch.ones(len(pos_z), device=device),
                    torch.zeros(len(neg_z), device=device),
                ]
            )
            l_foc = focal_loss(probs, targets, p["focal_gamma"], p["focal_alpha"])

            loss = combined_loss(l_tri, l_foc, p["lambda_triplet"])

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        avg_loss = epoch_loss / max(n_batches, 1)

        if epoch % p["val_every"] == 0:
            proj_head.eval()
            dist_clf.eval()
            with torch.no_grad():
                val_proj = proj_head(val_emb)
                val_dists = torch.pairwise_distance(
                    val_proj, centroid.unsqueeze(0).expand_as(val_proj)
                )
                val_probs = dist_clf(val_dists)

            val_labels = np.array(
                [1] * n_val_pos + [0] * (len(all_val_ids) - n_val_pos)
            )
            val_probs_np = val_probs.cpu().numpy()
            met = evaluate(val_probs_np, val_labels)
            met["epoch"] = epoch
            met["train_loss"] = avg_loss
            met["kappa"] = dist_clf.kappa.item()
            met["c"] = dist_clf.c.item()
            epoch_metrics_log.append(met)

            log.info(
                "Epoch %d/%d | loss=%.4f | AUPRC=%.4f | AUROC=%.4f | P@K=%.4f | F1=%.4f | MCC=%.4f | κ=%.2f c=%.2f",
                epoch,
                p["n_epochs"],
                avg_loss,
                met["auprc"],
                met["auroc"],
                met["precision_at_k"],
                met["opt_f1"],
                met["opt_mcc"],
                met["kappa"],
                met["c"],
            )
        else:
            log.info("Epoch %d/%d | loss=%.4f", epoch, p["n_epochs"], avg_loss)

    # --- Save outputs (if run_dir configured) ---
    out_cfg = cfg.get("output", {})
    run_dir_str = out_cfg.get("run_dir")
    if run_dir_str is None:
        return epoch_metrics_log

    run_dir = Path(run_dir_str)
    run_dir.mkdir(parents=True, exist_ok=True)

    save_checkpoint = out_cfg.get("save_checkpoint", True)

    # Always save metrics
    if epoch_metrics_log:
        with open(run_dir / "metrics.json", "w") as f:
            json.dump(epoch_metrics_log[-1], f, indent=2)

        with open(run_dir / "metrics_history.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=epoch_metrics_log[0].keys())
            writer.writeheader()
            writer.writerows(epoch_metrics_log)

    if save_checkpoint:
        torch.save(
            {
                "proj_head": proj_head.state_dict(),
                "dist_clf": dist_clf.state_dict(),
                "centroid": centroid.cpu(),
            },
            run_dir / "checkpoint.pt",
        )

        # Predictions CSV
        proj_head.eval()
        dist_clf.eval()
        with torch.no_grad():
            val_proj = proj_head(val_emb)
            val_dists = torch.pairwise_distance(
                val_proj, centroid.unsqueeze(0).expand_as(val_proj)
            )
            val_probs_final = dist_clf(val_dists).cpu().numpy()

        val_labels = np.array([1] * n_val_pos + [0] * (len(all_val_ids) - n_val_pos))
        with open(run_dir / "preds.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["seq_id", "label", "prob", "distance"])
            for sid, lab, prob, dist_val in zip(
                all_val_ids, val_labels, val_probs_final, val_dists.cpu().numpy()
            ):
                writer.writerow([sid, int(lab), f"{prob:.10g}", f"{dist_val:.10g}"])

    log.info("Saved to %s", run_dir)
    return epoch_metrics_log


def main() -> None:
    parser = argparse.ArgumentParser(description="Metric learning training")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=None, help="Override config seed")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    seed = args.seed if args.seed is not None else cfg["params"]["seed"]

    epoch_metrics_log = train_run(cfg, seed)

    # Save config copy
    run_dir = Path(cfg["output"]["run_dir"])
    shutil.copy2(args.config, run_dir / "config_resolved.yaml")
    with open(run_dir / "git_commit_hash.txt", "w") as f:
        f.write(get_git_hash() + "\n")

    log.info("Done. Final AUPRC=%.4f", epoch_metrics_log[-1]["auprc"])


if __name__ == "__main__":
    main()
