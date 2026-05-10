"""Build balanced 1:1 Train-Sub-Bal and Val-Sub-Bal datasets (5-fold).

For each fold, negatives are randomly subsampled to match the positive count.
"""

configfile: "configs/dataset/balanced_sub.yaml"


N_FOLDS = config["params"]["n_folds"]
SEED = config["params"]["seed"]
CV_DIR = config["input"]["cv_dir"]
BAL_DIR = config["output"]["balanced_sub_dir"]

FOLDS = [f"S{i}" for i in range(1, N_FOLDS + 1)]
SPLITS = ["Train-Sub", "Val-Sub"]


wildcard_constraints:
    fold="S[0-9]+",
    split="Train-Sub|Val-Sub",


rule all:
    input:
        expand(f"{BAL_DIR}/{{fold}}-{{split}}-Bal.fasta", fold=FOLDS, split=SPLITS),
        config["output"]["report_json"],
        config["output"]["config_resolved"],
        config["output"]["git_commit_hash"],


rule balance_sub:
    input:
        fasta=f"{CV_DIR}/{{fold}}-{{split}}.fasta",
    output:
        fasta=f"{BAL_DIR}/{{fold}}-{{split}}-Bal.fasta",
        report=f"{BAL_DIR}/{{fold}}-{{split}}-Bal_report.json",
    params:
        seed=SEED,
        fold_label="{fold}",
        split_label="{split}",
    log:
        f"{BAL_DIR}/logs/{{fold}}-{{split}}-Bal.log",
    shell:
        r"""
        uv run python src/data/build_balanced_sub.py \
          --input-fasta {input.fasta} \
          --output-fasta {output.fasta} \
          --report-json {output.report} \
          --seed {params.seed} \
          --fold-label {params.fold_label} \
          --split-label {params.split_label} \
          > {log} 2>&1
        """


rule aggregate_reports:
    input:
        fold_reports=expand(
            f"{BAL_DIR}/{{fold}}-{{split}}-Bal_report.json",
            fold=FOLDS, split=SPLITS,
        ),
    output:
        summary=config["output"]["report_json"],
    run:
        import json

        summary = {"folds": {}}
        for report_path in input.fold_reports:
            with open(report_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            key = f"{data['fold']}-{data['split']}"
            summary["folds"][key] = {
                "positive_count": data["output"]["positive_count"],
                "negative_count": data["output"]["negative_count"],
                "total_count": data["output"]["total_count"],
                "negatives_removed": data["negatives_removed"],
            }
        with open(output.summary, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, sort_keys=True)
            f.write("\n")


rule provenance:
    input:
        config_file="configs/dataset/balanced_sub.yaml",
    output:
        config_resolved=config["output"]["config_resolved"],
        git_commit_hash=config["output"]["git_commit_hash"],
    shell:
        r"""
        cp {input.config_file} {output.config_resolved}
        git rev-parse HEAD > {output.git_commit_hash}
        """
