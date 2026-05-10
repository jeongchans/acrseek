"""Build balanced 1:1 training datasets for AcrNET reproduction (5-fold)."""

configfile: "configs/dataset/balanced_train.yaml"


N_FOLDS = config["params"]["n_folds"]
BAL_DIR = config["output"]["balanced_dir"]
SPLITS_DIR = config["input"]["splits_dir"]
SEED = config["params"]["seed"]
MMSEQS_BIN = config["params"]["mmseqs_bin"]
THREADS = config["params"]["threads"]

FOLDS = [f"S{i}" for i in range(1, N_FOLDS + 1)]

NEG = config["params"]["negative"]
POS = config["params"]["positive"]

POS_CLUSTER_IDS = ",".join(str(x) for x in POS["cluster_id_candidates"])


rule all:
    input:
        expand(f"{BAL_DIR}/{{fold}}-Train-Bal.fasta", fold=FOLDS),
        expand(f"{BAL_DIR}/{{fold}}-balanced_report.json", fold=FOLDS),
        config["output"]["report_json"],
        config["output"]["config_resolved"],
        config["output"]["git_commit_hash"],


rule normalize_pacrispr_headers:
    """Rewrite PaCRISPR FASTA headers so BioPython and mmseqs2 use the same ID.

    PaCRISPR uses UniProt-style headers (>sp|ACCESSION|ENTRY ...) where mmseqs2
    extracts ACCESSION as the ID, but BioPython uses the full first token.
    This rule rewrites headers to >ACCESSION ENTRY ... for consistency.
    """
    input:
        raw_fasta=config["input"]["pacrispr_neg"],
    output:
        norm_fasta=f"{BAL_DIR}/shared/PaCRISPR_Negative_normalized.fasta",
    run:
        from pathlib import Path

        lines_out = []
        with open(input.raw_fasta, "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith(">"):
                    # >sp|Q71AW2|RBP_BPLP2... -> >Q71AW2 RBP_BPLP2...
                    header = line[1:].strip()
                    parts = header.split("|", maxsplit=2)
                    if len(parts) == 3:
                        accession = parts[1]
                        rest = parts[2]
                        lines_out.append(f">{accession} {rest}\n")
                    else:
                        lines_out.append(line)
                else:
                    lines_out.append(line)
        Path(output.norm_fasta).parent.mkdir(parents=True, exist_ok=True)
        with open(output.norm_fasta, "w", encoding="utf-8") as f:
            f.writelines(lines_out)


rule cluster_pacrispr_neg_40:
    """Shared step: cluster PaCRISPR training negatives at 40% identity."""
    input:
        input_fasta=f"{BAL_DIR}/shared/PaCRISPR_Negative_normalized.fasta",
    output:
        output_fasta=config["output"]["pacrispr_neg_40"],
        report_json=config["output"]["pacrispr_neg_40_report"],
    params:
        workdir=f"{BAL_DIR}/shared/work_cluster_neg",
        mmseqs_bin=MMSEQS_BIN,
        min_seq_id=NEG["cluster_id"],
        coverage=NEG["coverage"],
        cov_mode=NEG["cov_mode"],
        threads=THREADS,
        strategy=POS["representative_strategy"],
    log:
        f"{BAL_DIR}/shared/cluster_pacrispr_neg_40.log",
    shell:
        r"""
        uv run python src/data/cluster_seq_identity.py \
          --input-fasta {input.input_fasta} \
          --output-fasta {output.output_fasta} \
          --report-json {output.report_json} \
          --workdir {params.workdir} \
          --mmseqs-bin {params.mmseqs_bin} \
          --min-seq-id {params.min_seq_id} \
          --coverage {params.coverage} \
          --cov-mode {params.cov_mode} \
          --threads {params.threads} \
          --representative-strategy {params.strategy} \
          > {log} 2>&1
        """


rule build_balanced_fold:
    """Per-fold: build balanced positive + negative training set."""
    input:
        p_filt=config["input"]["p_filt"],
        pacrispr_neg_40=config["output"]["pacrispr_neg_40"],
        test_pos=f"{SPLITS_DIR}/P40-{{fold}}.fasta",
        test_neg=f"{SPLITS_DIR}/N40-{{fold}}.fasta",
    output:
        pos_bal=f"{BAL_DIR}/{{fold}}-P-Bal.fasta",
        neg_bal=f"{BAL_DIR}/{{fold}}-N-Bal.fasta",
        combined=f"{BAL_DIR}/{{fold}}-Train-Bal.fasta",
        report=f"{BAL_DIR}/{{fold}}-balanced_report.json",
    params:
        workdir=f"{BAL_DIR}/work/{{fold}}",
        fold_label="{fold}",
        seed=SEED,
        mmseqs_bin=MMSEQS_BIN,
        threads=THREADS,
        neg_leakage_id=NEG["leakage_search_id"],
        neg_leakage_coverage=NEG["leakage_search_coverage"],
        neg_leakage_cov_mode=NEG["leakage_search_cov_mode"],
        pos_leakage_id=POS["leakage_search_id"],
        pos_leakage_coverage=POS["leakage_search_coverage"],
        pos_leakage_cov_mode=POS["leakage_search_cov_mode"],
        pos_cluster_ids=POS_CLUSTER_IDS,
        pos_cluster_coverage=POS["cluster_coverage"],
        pos_cluster_cov_mode=POS["cluster_cov_mode"],
        pos_rep_strategy=POS["representative_strategy"],
    log:
        f"{BAL_DIR}/work/{{fold}}/build_balanced.log",
    shell:
        r"""
        uv run python src/data/build_balanced_train.py \
          --p-filt-fasta {input.p_filt} \
          --pacrispr-neg-40 {input.pacrispr_neg_40} \
          --test-pos-fasta {input.test_pos} \
          --test-neg-fasta {input.test_neg} \
          --output-pos-bal {output.pos_bal} \
          --output-neg-bal {output.neg_bal} \
          --output-combined {output.combined} \
          --report-json {output.report} \
          --workdir {params.workdir} \
          --fold-label {params.fold_label} \
          --seed {params.seed} \
          --mmseqs-bin {params.mmseqs_bin} \
          --threads {params.threads} \
          --neg-leakage-id {params.neg_leakage_id} \
          --neg-leakage-coverage {params.neg_leakage_coverage} \
          --neg-leakage-cov-mode {params.neg_leakage_cov_mode} \
          --pos-leakage-id {params.pos_leakage_id} \
          --pos-leakage-coverage {params.pos_leakage_coverage} \
          --pos-leakage-cov-mode {params.pos_leakage_cov_mode} \
          --pos-cluster-ids {params.pos_cluster_ids} \
          --pos-cluster-coverage {params.pos_cluster_coverage} \
          --pos-cluster-cov-mode {params.pos_cluster_cov_mode} \
          --pos-representative-strategy {params.pos_rep_strategy} \
          > {log} 2>&1
        """


rule aggregate_reports:
    """Merge per-fold reports into a single summary."""
    input:
        fold_reports=expand(f"{BAL_DIR}/{{fold}}-balanced_report.json", fold=FOLDS),
    output:
        summary=config["output"]["report_json"],
    run:
        import json

        summary = {"folds": {}}
        for report_path in input.fold_reports:
            with open(report_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            fold_label = data["fold"]
            summary["folds"][fold_label] = {
                "negative_count": data["combined"]["negative_count"],
                "positive_count": data["combined"]["positive_count"],
                "total_count": data["combined"]["total_count"],
                "balance_ratio": data["combined"]["balance_ratio"],
                "positive_cutoff": data["positive"]["selected_cutoff"],
                "positive_subsampled": data["positive"]["subsampled"],
            }
        with open(output.summary, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, sort_keys=True)
            f.write("\n")


rule provenance:
    input:
        config_file="configs/dataset/balanced_train.yaml",
    output:
        config_resolved=config["output"]["config_resolved"],
        git_commit_hash=config["output"]["git_commit_hash"],
    shell:
        r"""
        cp {input.config_file} {output.config_resolved}
        git rev-parse HEAD > {output.git_commit_hash}
        """
