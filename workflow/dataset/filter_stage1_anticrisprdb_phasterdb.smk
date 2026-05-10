"""Stage-1 filter workflow for anti-CRISPRdb and PHASTERdb."""

configfile: "configs/dataset/stage1_filter.yaml"


rule all:
    input:
        config["output"]["positive_experimental_fasta"],
        config["output"]["positive_experimental_report"],
        config["output"]["positive_filt"],
        config["output"]["negative_filt"],
        config["output"]["removed_negative_ids"],
        config["output"]["report_json"],
        config["output"]["config_resolved"],
        config["output"]["git_commit_hash"],


rule extract_experimental_anticrisprdb:
    input:
        positive_csv=config["input"]["positive_csv"],
        script="src/data/extract_experimental_anticrisprdb.py",
    output:
        positive_experimental_fasta=config["output"]["positive_experimental_fasta"],
        positive_experimental_report=config["output"]["positive_experimental_report"],
    params:
        source_labels=" ".join(config["params"]["positive_source_labels"]),
    shell:
        r"""
        python {input.script} \
          --input-csv {input.positive_csv} \
          --output-fasta {output.positive_experimental_fasta} \
          --report-json {output.positive_experimental_report} \
          --allowed-sources {params.source_labels}
        """


rule stage1_filter:
    input:
        positive_fasta=config["output"]["positive_experimental_fasta"],
        negative_fasta=config["input"]["negative_fasta"],
        config_file="configs/dataset/stage1_filter.yaml",
        script="src/data/stage1_filter.py",
    output:
        positive_filt=config["output"]["positive_filt"],
        negative_filt=config["output"]["negative_filt"],
        removed_negative_ids=config["output"]["removed_negative_ids"],
        report_json=config["output"]["report_json"],
        config_resolved=config["output"]["config_resolved"],
        git_commit_hash=config["output"]["git_commit_hash"],
    params:
        min_len=config["params"]["min_len"],
        max_len=config["params"]["max_len"],
        canonical_aa=config["params"]["canonical_aa"],
        mmseqs_bin=config["params"]["homolog"]["mmseqs_bin"],
        min_seq_id=config["params"]["homolog"]["min_seq_id"],
        coverage=config["params"]["homolog"]["coverage"],
        cov_mode=config["params"]["homolog"]["cov_mode"],
        threads=config["params"]["homolog"]["threads"],
    shell:
        r"""
        python {input.script} \
          --positive-in {input.positive_fasta} \
          --negative-in {input.negative_fasta} \
          --positive-out {output.positive_filt} \
          --negative-out {output.negative_filt} \
          --removed-negative-ids-out {output.removed_negative_ids} \
          --report-json {output.report_json} \
          --workdir data/interim/stage1_filter_work \
          --min-len {params.min_len} \
          --max-len {params.max_len} \
          --canonical-aa {params.canonical_aa} \
          --mmseqs-bin {params.mmseqs_bin} \
          --min-seq-id {params.min_seq_id} \
          --coverage {params.coverage} \
          --cov-mode {params.cov_mode} \
          --threads {params.threads}

        cp {input.config_file} {output.config_resolved}
        git rev-parse HEAD > {output.git_commit_hash}
        """
