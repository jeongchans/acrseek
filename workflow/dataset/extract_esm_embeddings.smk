"""Extract mean-pooled ESM embeddings for P40+N40 sequences."""

configfile: "configs/dataset/esm_embeddings.yaml"


EMB_DIR = config["output"]["embeddings_dir"]
MODELS = config["params"]["models"]


rule all:
    input:
        expand(f"{EMB_DIR}/{{model}}/embeddings.pt", model=MODELS),
        expand(f"{EMB_DIR}/{{model}}/metadata.json", model=MODELS),
        config["output"]["config_resolved"],
        config["output"]["git_commit_hash"],


rule extract_embeddings:
    input:
        pos=config["input"]["positive_fasta"],
        neg=config["input"]["negative_fasta"],
    output:
        pt=f"{EMB_DIR}/{{model}}/embeddings.pt",
        meta=f"{EMB_DIR}/{{model}}/metadata.json",
    params:
        token_budget=config["params"]["token_budget"],
        device=config["params"]["device"],
    log:
        f"{EMB_DIR}/{{model}}/extract.log",
    shell:
        r"""
        python src/data/extract_esm_embeddings.py \
            --fasta {input.pos} {input.neg} \
            --model-name {wildcards.model} \
            --output-pt {output.pt} \
            --output-metadata {output.meta} \
            --token-budget {params.token_budget} \
            --device {params.device} \
            > {log} 2>&1
        """


rule provenance:
    input:
        config_file="configs/dataset/esm_embeddings.yaml",
    output:
        config_resolved=config["output"]["config_resolved"],
        git_commit_hash=config["output"]["git_commit_hash"],
    shell:
        r"""
        cp {input.config_file} {output.config_resolved}
        git rev-parse HEAD > {output.git_commit_hash}
        """
