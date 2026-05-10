"""Stage-2 filter workflow: 40% sequence-identity clustering on P-filt/N-filt."""

configfile: "configs/dataset/stage2_filter_40.yaml"


rule all:
    input:
        config["output"]["positive_40"],
        config["output"]["negative_40"],
        config["output"]["positive_report_json"],
        config["output"]["negative_report_json"],
        config["output"]["summary_report_json"],
        config["output"]["config_resolved"],
        config["output"]["git_commit_hash"],


rule cluster_positive_40:
    input:
        input_fasta=config["input"]["positive_filt"],
        script="src/data/cluster_seq_identity.py",
    output:
        output_fasta=config["output"]["positive_40"],
        report_json=config["output"]["positive_report_json"],
    log:
        "data/interim/stage2_filter_work/logs/cluster_positive_40.log",
    params:
        workdir="data/interim/stage2_filter_work/positive",
        mmseqs_bin=config["params"]["cluster"]["mmseqs_bin"],
        min_seq_id=config["params"]["cluster"]["min_seq_id"],
        coverage=config["params"]["cluster"]["coverage"],
        cov_mode=config["params"]["cluster"]["cov_mode"],
        threads=config["params"]["cluster"]["threads"],
        representative_strategy=config["params"]["cluster"]["representative_strategy"],
    shell:
        r"""
        python {input.script} \
          --input-fasta {input.input_fasta} \
          --output-fasta {output.output_fasta} \
          --report-json {output.report_json} \
          --workdir {params.workdir} \
          --mmseqs-bin {params.mmseqs_bin} \
          --min-seq-id {params.min_seq_id} \
          --coverage {params.coverage} \
          --cov-mode {params.cov_mode} \
          --threads {params.threads} \
          --representative-strategy {params.representative_strategy} \
          > {log} 2>&1
        """


rule cluster_negative_40:
    input:
        input_fasta=config["input"]["negative_filt"],
        script="src/data/cluster_seq_identity.py",
    output:
        output_fasta=config["output"]["negative_40"],
        report_json=config["output"]["negative_report_json"],
    log:
        "data/interim/stage2_filter_work/logs/cluster_negative_40.log",
    params:
        workdir="data/interim/stage2_filter_work/negative",
        mmseqs_bin=config["params"]["cluster"]["mmseqs_bin"],
        min_seq_id=config["params"]["cluster"]["min_seq_id"],
        coverage=config["params"]["cluster"]["coverage"],
        cov_mode=config["params"]["cluster"]["cov_mode"],
        threads=config["params"]["cluster"]["threads"],
        representative_strategy=config["params"]["cluster"]["representative_strategy"],
    shell:
        r"""
        python {input.script} \
          --input-fasta {input.input_fasta} \
          --output-fasta {output.output_fasta} \
          --report-json {output.report_json} \
          --workdir {params.workdir} \
          --mmseqs-bin {params.mmseqs_bin} \
          --min-seq-id {params.min_seq_id} \
          --coverage {params.coverage} \
          --cov-mode {params.cov_mode} \
          --threads {params.threads} \
          --representative-strategy {params.representative_strategy} \
          > {log} 2>&1
        """


rule summarize_stage2:
    input:
        positive_report=config["output"]["positive_report_json"],
        negative_report=config["output"]["negative_report_json"],
        positive_40=config["output"]["positive_40"],
        negative_40=config["output"]["negative_40"],
        config_file="configs/dataset/stage2_filter_40.yaml",
        script="src/data/summarize_stage2_filter.py",
    output:
        summary_report=config["output"]["summary_report_json"],
        config_resolved=config["output"]["config_resolved"],
        git_commit_hash=config["output"]["git_commit_hash"],
    log:
        "data/interim/stage2_filter_work/logs/summarize_stage2.log",
    shell:
        r"""
        python {input.script} \
          --positive-report {input.positive_report} \
          --negative-report {input.negative_report} \
          --summary-report {output.summary_report} \
          --config-file {input.config_file} \
          --config-resolved {output.config_resolved} \
          --git-commit-hash {output.git_commit_hash} \
          > {log} 2>&1
        """
