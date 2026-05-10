"""Generate train/test FASTA files for 5-fold cross-validation."""

configfile: "configs/dataset/cv_datasets.yaml"


N_FOLDS = config["params"]["n_folds"]
SPLITS_DIR = config["input"]["splits_dir"]
CV_DIR = config["output"]["cv_dir"]

FOLDS = [f"S{i}" for i in range(1, N_FOLDS + 1)]


rule all:
    input:
        expand(f"{CV_DIR}/{{fold}}-Test.fasta", fold=FOLDS),
        expand(f"{CV_DIR}/{{fold}}-Train-Total.fasta", fold=FOLDS),
        config["output"]["config_resolved"],
        config["output"]["git_commit_hash"],


rule make_test:
    """Concatenate P40-Si and N40-Si into Si-Test.fasta."""
    input:
        pos=f"{SPLITS_DIR}/P40-{{fold}}.fasta",
        neg=f"{SPLITS_DIR}/N40-{{fold}}.fasta",
    output:
        f"{CV_DIR}/{{fold}}-Test.fasta",
    shell:
        "cat {input.pos} {input.neg} > {output}"


rule make_train:
    """Concatenate remaining folds into Si-Train-Total.fasta."""
    input:
        pos=lambda wc: [
            f"{SPLITS_DIR}/P40-{f}.fasta"
            for f in FOLDS if f != wc.fold
        ],
        neg=lambda wc: [
            f"{SPLITS_DIR}/N40-{f}.fasta"
            for f in FOLDS if f != wc.fold
        ],
    output:
        f"{CV_DIR}/{{fold}}-Train-Total.fasta",
    shell:
        "cat {input.pos} {input.neg} > {output}"


rule provenance:
    input:
        config_file="configs/dataset/cv_datasets.yaml",
    output:
        config_resolved=config["output"]["config_resolved"],
        git_commit_hash=config["output"]["git_commit_hash"],
    shell:
        r"""
        cp {input.config_file} {output.config_resolved}
        git rev-parse HEAD > {output.git_commit_hash}
        """
