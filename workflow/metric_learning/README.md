# Metric Learning Workflows

## HP Grid Search

Run HP grid search across all embeddings and folds.

```bash
snakemake -s workflow/metric_learning/hp_search.smk -j 1
```

Notes:
- Each embedding × fold runs `src.training.hp_search` with a single fold.
- GPU required. Folds run sequentially (`resources: gpu=1`).
- Resume supported: completed trials in `fold_summary.csv` are automatically skipped.
- Parameters are configured in `configs/metric_learning/hp_search.yaml`.
- Per-embedding HP search configs are in `experiments/metric_learning/config/`.

### Adding a new embedding

1. Create a per-embedding config (e.g., `experiments/metric_learning/config/hp_search_esm2_3b.yaml`).
2. Add an entry to `configs/metric_learning/hp_search.yaml`:

```yaml
embeddings:
  esm2_3b:
    config: experiments/metric_learning/config/hp_search_esm2_3b.yaml
    base_dir: experiments/metric_learning/runs/hp_search_esm2_3b
```

3. Run the workflow.

## Outer Loop Evaluation

Train on Train-Sub with confirmed HP, evaluate on held-out Test for each fold.

```bash
snakemake -s workflow/metric_learning/outer_eval.smk -j 1
```

Notes:
- Uses single HP (lr=3e-5, d=256, λ=0.5, m=1.0) and median epoch (260) from inner loop.
- Trains on Train-Sub (not Train-Total) because epoch was calibrated for Train-Sub.
- Val-Sub is used for monitoring only (no decisions).
- Test metrics include threshold-free (AUPRC, AUROC, P@K) and threshold-based (oracle + inner loop fixed threshold).
- Parameters are configured in `configs/metric_learning/outer_eval.yaml`.
- Per-embedding configs are in `experiments/metric_learning/config/`.
