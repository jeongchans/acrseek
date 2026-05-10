# AcrSeek
Metric learning pipeline for anti-CRISPR (Acr) protein detection.

## Environment

```bash
mamba env create -n acrseek -f env/environment.yml
mamba activate acrseek
uv pip install torch --index-url https://download.pytorch.org/whl/cu130
uv pip install -r env/pyproject.toml
```

## Reproduction

```bash
snakemake -s workflow/dataset/<file>.smk -j 1
snakemake -s workflow/metric_learning/hp_search.smk -j 1
snakemake -s workflow/metric_learning/outer_eval.smk -j 1
```

See `workflow/dataset/README.md` and `workflow/metric_learning/README.md`.

## Data and model availability
- Processed splits, ESM embeddings, and trained model weights will be archived on Zenodo (DOI to be added upon acceptance).
- Raw source data must be obtained from their respective databases; provenance and access information are documented in the dataset pipeline.

## License
TBD. To be added upon acceptance.

## Citation
TBD. To be added upon acceptance.
