"""Evaluation metrics for binary classification under extreme imbalance."""

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    matthews_corrcoef,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


def find_optimal_threshold(probs: np.ndarray, labels: np.ndarray) -> dict:
    """Find threshold that maximizes F1 score on the PR curve.

    Returns dict with: threshold, f1, precision, recall, mcc.
    """
    prec_arr, rec_arr, thresholds = precision_recall_curve(labels, probs)
    # precision_recall_curve returns n+1 values; last is (1, 0) sentinel
    prec_arr = prec_arr[:-1]
    rec_arr = rec_arr[:-1]

    with np.errstate(divide="ignore", invalid="ignore"):
        f1_arr = 2 * prec_arr * rec_arr / (prec_arr + rec_arr)
    f1_arr = np.nan_to_num(f1_arr, nan=0.0)

    best_idx = int(np.argmax(f1_arr))
    best_thresh = float(thresholds[best_idx])
    best_f1 = float(f1_arr[best_idx])
    best_prec = float(prec_arr[best_idx])
    best_rec = float(rec_arr[best_idx])

    # MCC at optimal threshold
    preds = (probs >= best_thresh).astype(int)
    mcc = float(matthews_corrcoef(labels, preds))

    return {
        "opt_threshold": best_thresh,
        "opt_f1": best_f1,
        "opt_precision": best_prec,
        "opt_recall": best_rec,
        "opt_mcc": mcc,
    }


def evaluate_at_threshold(
    probs: np.ndarray, labels: np.ndarray, threshold: float
) -> dict:
    """Compute classification metrics at a fixed threshold.

    Returns dict with: f1, precision, recall, mcc (prefixed with 'fixed_').
    """
    preds = (probs >= threshold).astype(int)
    tp = int(((preds == 1) & (labels == 1)).sum())
    fp = int(((preds == 1) & (labels == 0)).sum())
    fn = int(((preds == 0) & (labels == 1)).sum())

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    mcc = float(matthews_corrcoef(labels, preds))

    return {
        "fixed_threshold": threshold,
        "fixed_f1": f1,
        "fixed_precision": precision,
        "fixed_recall": recall,
        "fixed_mcc": mcc,
    }


def evaluate(probs: np.ndarray, labels: np.ndarray) -> dict:
    """Compute evaluation metrics.

    Returns dict with threshold-free metrics (auprc, auroc, precision_at_k,
    recall_at_k, fpr_at_tpr95) and threshold-based metrics (opt_threshold,
    opt_f1, opt_precision, opt_recall, opt_mcc).
    K = number of positives.
    """
    n_pos = int(labels.sum())

    auprc = float(average_precision_score(labels, probs))
    auroc = float(roc_auc_score(labels, probs))

    # Precision@K and Recall@K where K = n_pos
    top_k_idx = np.argsort(probs)[::-1][:n_pos]
    tp_at_k = labels[top_k_idx].sum()
    precision_at_k = float(tp_at_k / n_pos) if n_pos > 0 else 0.0
    recall_at_k = float(tp_at_k / n_pos) if n_pos > 0 else 0.0

    # FPR @ TPR=0.95
    fpr_arr, tpr_arr, _ = roc_curve(labels, probs)
    idx_95 = np.searchsorted(tpr_arr, 0.95)
    fpr_at_tpr95 = float(fpr_arr[min(idx_95, len(fpr_arr) - 1)])

    # Optimal threshold (F1-maximizing) and related metrics
    opt_metrics = find_optimal_threshold(probs, labels)

    return {
        "auprc": auprc,
        "auroc": auroc,
        "precision_at_k": precision_at_k,
        "recall_at_k": recall_at_k,
        "fpr_at_tpr95": fpr_at_tpr95,
        **opt_metrics,
    }
