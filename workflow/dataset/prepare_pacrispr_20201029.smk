"""Extraction-only workflow for PaCRISPR raw zip snapshots."""

rule all:
    input:
        "data/interim/pacrispr/20201029/training",
        "data/interim/pacrispr/20201029/independent",
        "data/interim/pacrispr/20201029/case_study",


rule extract_training:
    input:
        "data/raw/pacrispr/PaCRISPR_Training_Dataset.zip"
    output:
        directory("data/interim/pacrispr/20201029/training")
    shell:
        r"""
        mkdir -p {output}
        unzip -o {input} -d {output}
        entries=("{output}"/*)
        if [ "${{#entries[@]}}" -eq 1 ] && [ -d "${{entries[0]}}" ]; then
            shopt -s dotglob nullglob
            mv "${{entries[0]}}"/* "{output}/"
            rmdir "${{entries[0]}}"
        fi
        """


rule extract_independent:
    input:
        "data/raw/pacrispr/PaCRISPR_Independent_Dataset.zip"
    output:
        directory("data/interim/pacrispr/20201029/independent")
    shell:
        r"""
        mkdir -p {output}
        unzip -o {input} -d {output}
        entries=("{output}"/*)
        if [ "${{#entries[@]}}" -eq 1 ] && [ -d "${{entries[0]}}" ]; then
            shopt -s dotglob nullglob
            mv "${{entries[0]}}"/* "{output}/"
            rmdir "${{entries[0]}}"
        fi
        """


rule extract_case_study:
    input:
        "data/raw/pacrispr/PaCRISPR_Case_Study.zip"
    output:
        directory("data/interim/pacrispr/20201029/case_study")
    shell:
        r"""
        mkdir -p {output}
        unzip -o {input} -d {output}
        entries=("{output}"/*)
        if [ "${{#entries[@]}}" -eq 1 ] && [ -d "${{entries[0]}}" ]; then
            shopt -s dotglob nullglob
            mv "${{entries[0]}}"/* "{output}/"
            rmdir "${{entries[0]}}"
        fi
        """
