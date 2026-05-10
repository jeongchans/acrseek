"""HP grid search for metric learning across embeddings and folds."""

configfile: "configs/metric_learning/hp_search.yaml"

import csv as _csv
import yaml as _yaml


EMBEDDINGS = config["embeddings"]
N_FOLDS = config["n_folds"]
FOLD_NAMES = [f"S{i}" for i in range(1, N_FOLDS + 1)]

# Build all expected output paths
ALL_FOLD_SUMMARIES = []
ALL_GLOBAL_SUMMARIES = []
for emb_name, emb_cfg in EMBEDDINGS.items():
    bd = emb_cfg["base_dir"]
    ALL_FOLD_SUMMARIES.extend(f"{bd}/{fold}/fold_summary.csv" for fold in FOLD_NAMES)
    ALL_GLOBAL_SUMMARIES.append(f"{bd}/global_summary.csv")


rule all:
    input:
        ALL_GLOBAL_SUMMARIES,
        config["output"]["config_resolved"],
        config["output"]["git_commit_hash"],


for _emb_name, _emb_cfg in EMBEDDINGS.items():
    _bd = _emb_cfg["base_dir"]
    _hp_config = _emb_cfg["config"]

    for _fi, _fold in enumerate(FOLD_NAMES):

        rule:
            name:
                f"hp_search_{_emb_name}_{_fold}"
            input:
                config=_hp_config,
            output:
                summary=f"{_bd}/{_fold}/fold_summary.csv",
                best=f"{_bd}/{_fold}/best_config.yaml",
            log:
                f"{_bd}/{_fold}/hp_search.log",
            params:
                fold_idx=_fi,
            resources:
                gpu=1,
            shell:
                r"""
                uv run python -m src.training.hp_search \
                    --config {input.config} \
                    --folds {params.fold_idx} \
                    > {log} 2>&1
                """

    rule:
        name:
            f"global_summary_{_emb_name}"
        input:
            bests=[f"{_bd}/{fold}/best_config.yaml" for fold in FOLD_NAMES],
        output:
            summary=f"{_bd}/global_summary.csv",
        run:
            rows = []
            for path in input.bests:
                with open(path) as f:
                    rows.append(_yaml.safe_load(f))
            if rows:
                with open(output.summary, "w", newline="") as f:
                    writer = _csv.DictWriter(f, fieldnames=rows[0].keys())
                    writer.writeheader()
                    writer.writerows(rows)


rule provenance:
    input:
        config_file="configs/metric_learning/hp_search.yaml",
    output:
        config_resolved=config["output"]["config_resolved"],
        git_commit_hash=config["output"]["git_commit_hash"],
    shell:
        r"""
        cp {input.config_file} {output.config_resolved}
        git rev-parse HEAD > {output.git_commit_hash}
        """
