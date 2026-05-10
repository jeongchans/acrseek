"""Split each Si-Train-Total into Si-Train-Sub and Si-Val-Sub."""

configfile: "configs/dataset/cv_train_val.yaml"


N_FOLDS = config["params"]["n_folds"]
CV_DIR = config["output"]["cv_dir"]
VAL_FRACTION = config["params"]["val_fraction"]
SEED = config["params"]["seed"]

FOLDS = [f"S{i}" for i in range(1, N_FOLDS + 1)]


rule all:
    input:
        expand(f"{CV_DIR}/{{fold}}-Train-Sub.fasta", fold=FOLDS),
        expand(f"{CV_DIR}/{{fold}}-Val-Sub.fasta", fold=FOLDS),
        expand(f"{CV_DIR}/train_val/{{fold}}-report.json", fold=FOLDS),
        config["output"]["config_resolved"],
        config["output"]["git_commit_hash"],


rule split_train_val:
    input:
        train_total=f"{CV_DIR}/{{fold}}-Train-Total.fasta",
        metadata_csv=config["input"]["metadata_csv"],
        script="src/data/split_train_val.py",
    output:
        train_sub=f"{CV_DIR}/{{fold}}-Train-Sub.fasta",
        val_sub=f"{CV_DIR}/{{fold}}-Val-Sub.fasta",
        report=f"{CV_DIR}/train_val/{{fold}}-report.json",
    log:
        f"data/interim/cv_work/logs/split_train_val_{{fold}}.log",
    params:
        val_fraction=VAL_FRACTION,
        seed=SEED,
    shell:
        r"""
        python {input.script} \
          --train-total-fasta {input.train_total} \
          --metadata-csv {input.metadata_csv} \
          --output-train {output.train_sub} \
          --output-val {output.val_sub} \
          --report-json {output.report} \
          --val-fraction {params.val_fraction} \
          --seed {params.seed} \
          --fold-label {wildcards.fold} \
          > {log} 2>&1
        """


rule provenance:
    input:
        config_file="configs/dataset/cv_train_val.yaml",
    output:
        config_resolved=config["output"]["config_resolved"],
        git_commit_hash=config["output"]["git_commit_hash"],
    shell:
        r"""
        cp {input.config_file} {output.config_resolved}
        git rev-parse HEAD > {output.git_commit_hash}
        """
