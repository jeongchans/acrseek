# Dataset Workflows

This directory keeps dataset workflows as separate `.smk` files.

## anti-CRISPRdb & PHASTERdb 2021-07-23 Snapshot

Download source data files.

```bash
snakemake -s workflow/dataset/download_sources_20210723.smk -j 1
```

## Stage-1 Filtering (anti-CRISPRdb + PHASTERdb)

Run after source downloads are ready.

```bash
snakemake -s workflow/dataset/filter_stage1_anticrisprdb_phasterdb.smk -j 1
```

Notes:
- Homolog search uses mmseqs2 (`mmseqs` executable must exist in PATH).
- Parameters and paths are configured in `configs/dataset/stage1_filter.yaml`.
- Positive set is extracted from `data/raw/anticrisprdb/dataset1.csv` first
  (experimental labels only), then Stage-1 quality/homolog filtering is applied.
- Stage-1 quality filter removes duplicate IDs and exact duplicate sequences
  before homolog filtering.

## Stage-2 Filtering (P-filt/N-filt -> P40/N40)

Run after Stage-1 outputs are ready.

```bash
snakemake -s workflow/dataset/filter_stage2_cluster_40.smk -j 1
```

Notes:
- Stage-2 applies 40% sequence identity clustering independently to `P-filt` and `N-filt`.
- The same reusable script (`src/data/cluster_seq_identity.py`) is executed once per input FASTA.
- Parameters and paths are configured in `configs/dataset/stage2_filter_40.yaml`.

## K-Fold Splits (P40/N40 -> 5-fold)

Run after Stage-2 outputs are ready.

```bash
snakemake -s workflow/dataset/generate_kfold_splits.smk -j 1
```

Notes:
- P40 is split using family-stratified assignment (Acr family proportions balanced across folds).
- N40 is split randomly with balanced fold sizes.
- Parameters and paths are configured in `configs/dataset/kfold_splits.yaml`.

## CV Datasets (5-fold Train/Test)

Run after K-Fold Splits are ready.

```bash
snakemake -s workflow/dataset/generate_cv_datasets.smk -j 4
```

Notes:
- For each fold Si, generates Si-Test (P40-Si + N40-Si) and Si-Train-Total (remaining 4 folds).
- Parameters and paths are configured in `configs/dataset/cv_datasets.yaml`.

## CV Inner-loop Train/Val Split (Train-Total -> Train-Sub + Val-Sub)

Run after CV Datasets are ready.

```bash
snakemake -s workflow/dataset/generate_cv_train_val.smk -j 5
```

Notes:
- For each fold Si, splits Si-Train-Total into Si-Train-Sub (80%) and Si-Val-Sub (20%).
- P40: family-stratified split preserving family proportions.
- N40: random split preserving positive:negative ratio.
- Parameters and paths are configured in `configs/dataset/cv_train_val.yaml`.

## ESM Embeddings

Run after Stage-2 outputs are ready.

```bash
snakemake -s workflow/dataset/extract_esm_embeddings.smk -j 1
```

Notes:
- Extracts mean-pooled embeddings from P40+N40 for 3 ESM models (ESM-1b 650M, ESM-2 650M, ESM-2 3B).
- Requires GPU (CUDA).
- Parameters and paths are configured in `configs/dataset/esm_embeddings.yaml`.

## PaCRISPR 2020-10-29 Snapshot

Run in this order:

1. Download source zip files.

```bash
snakemake -s workflow/dataset/download_sources_20201029.smk -j 1
```

2. Extract zip files into interim data.

```bash
snakemake -s workflow/dataset/prepare_pacrispr_20201029.smk -j 1
```

## Balanced Training Datasets for AcrNET Reproduction

Run after K-Fold Splits and PaCRISPR preparation are ready.

```bash
snakemake -s workflow/dataset/generate_balanced_train.smk -j 1
```

Notes:
- Builds 1:1 balanced training datasets (Si-Train-Bal) for AcrNET baseline reproduction.
- Negative pool: PaCRISPR training negatives clustered at 40% identity, with test-fold negative homologs removed.
- Positive pool: P-filt with test-fold positive leakage removed (>=90% identity), then clustered at adaptive cutoff (70~99%) to match negative count.
- Produces per-fold outputs: Si-P-Bal.fasta, Si-N-Bal.fasta, Si-Train-Bal.fasta.
- Parameters and paths are configured in `configs/dataset/balanced_train.yaml`.

## Balanced Sub Datasets for Fair AcrNET Comparison

Run after CV Inner-loop Train/Val Split is ready.

```bash
snakemake -s workflow/dataset/generate_balanced_sub.smk -j 1
```

Notes:
- Builds 1:1 balanced datasets (Si-Train-Sub-Bal, Si-Val-Sub-Bal) by subsampling negatives from Si-Train-Sub and Si-Val-Sub.
- Uses the same data source as AcrSeek-G2 (P40+N40, 40% between-similarity) for fair model-only comparison.
- No leakage filtering or clustering — simple random subsampling of negatives to match positive count.
- Parameters and paths are configured in `configs/dataset/balanced_sub.yaml`.
