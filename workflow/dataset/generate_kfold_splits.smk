"""Generate family-stratified 5-fold splits for P40/N40."""

configfile: "configs/dataset/kfold_splits.yaml"


N_FOLDS = config["params"]["n_folds"]
SPLITS_DIR = config["output"]["splits_dir"]

# Expected per-fold FASTA outputs
POS_FOLDS = expand(f"{SPLITS_DIR}/P40-S{{fold}}.fasta", fold=range(1, N_FOLDS + 1))
NEG_FOLDS = expand(f"{SPLITS_DIR}/N40-S{{fold}}.fasta", fold=range(1, N_FOLDS + 1))


rule all:
    input:
        POS_FOLDS,
        NEG_FOLDS,
        config["output"]["report_json"],
        config["output"]["fold_assignments_json"],
        config["output"]["config_resolved"],
        config["output"]["git_commit_hash"],


rule generate_splits:
    input:
        positive_fasta=config["input"]["positive_fasta"],
        negative_fasta=config["input"]["negative_fasta"],
        metadata_csv=config["input"]["metadata_csv"],
        config_file="configs/dataset/kfold_splits.yaml",
        script="src/data/generate_kfold_splits.py",
    output:
        report_json=config["output"]["report_json"],
        fold_assignments_json=config["output"]["fold_assignments_json"],
        config_resolved=config["output"]["config_resolved"],
        git_commit_hash=config["output"]["git_commit_hash"],
        pos_folds=POS_FOLDS,
        neg_folds=NEG_FOLDS,
    log:
        "data/interim/splits_work/logs/generate_kfold_splits.log",
    params:
        splits_dir=SPLITS_DIR,
        n_folds=N_FOLDS,
        seed=config["params"]["seed"],
    shell:
        r"""
        python {input.script} \
          --positive-fasta {input.positive_fasta} \
          --negative-fasta {input.negative_fasta} \
          --metadata-csv {input.metadata_csv} \
          --splits-dir {params.splits_dir} \
          --report-json {output.report_json} \
          --n-folds {params.n_folds} \
          --seed {params.seed} \
          > {log} 2>&1

        cp {input.config_file} {output.config_resolved}
        git rev-parse HEAD > {output.git_commit_hash}
        """
