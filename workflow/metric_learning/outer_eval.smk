"""Outer loop: train on Train-Total, evaluate on Test for each fold."""

configfile: "configs/metric_learning/outer_eval.yaml"

import csv as _csv
import json as _json

EMBEDDINGS = config["embeddings"]
N_FOLDS = config["n_folds"]
FOLD_NAMES = [f"S{i}" for i in range(1, N_FOLDS + 1)]

ALL_TEST_SUMMARIES = []
for emb_name, emb_cfg in EMBEDDINGS.items():
    bd = emb_cfg["base_dir"]
    ALL_TEST_SUMMARIES.append(f"{bd}/test_summary.csv")


rule all:
    input:
        ALL_TEST_SUMMARIES,
        config["output"]["config_resolved"],
        config["output"]["git_commit_hash"],


for _emb_name, _emb_cfg in EMBEDDINGS.items():
    _bd = _emb_cfg["base_dir"]
    _eval_config = _emb_cfg["config"]

    for _fi, _fold in enumerate(FOLD_NAMES):

        rule:
            name:
                f"outer_eval_{_emb_name}_{_fold}"
            input:
                config=_eval_config,
            output:
                metrics=f"{_bd}/{_fold}/test_metrics.json",
                preds=f"{_bd}/{_fold}/test_preds.csv",
                checkpoint=f"{_bd}/{_fold}/checkpoint.pt",
            log:
                f"{_bd}/{_fold}/outer_eval.log",
            params:
                fold_idx=_fi,
            resources:
                gpu=1,
            shell:
                r"""
                uv run python -m src.training.outer_eval \
                    --config {input.config} \
                    --folds {params.fold_idx} \
                    > {log} 2>&1
                """

    rule:
        name:
            f"test_summary_{_emb_name}"
        input:
            metrics=[f"{_bd}/{fold}/test_metrics.json" for fold in FOLD_NAMES],
        output:
            summary=f"{_bd}/test_summary.csv",
        run:
            rows = []
            for path in input.metrics:
                with open(path) as f:
                    rows.append(_json.load(f))
            if rows:
                with open(output.summary, "w", newline="") as f:
                    writer = _csv.DictWriter(f, fieldnames=rows[0].keys())
                    writer.writeheader()
                    writer.writerows(rows)


rule provenance:
    input:
        config_file="configs/metric_learning/outer_eval.yaml",
    output:
        config_resolved=config["output"]["config_resolved"],
        git_commit_hash=config["output"]["git_commit_hash"],
    shell:
        r"""
        cp {input.config_file} {output.config_resolved}
        git rev-parse HEAD > {output.git_commit_hash}
        """
