"""Download-only workflow migrated from legacy 20201029 Snakefile.

This workflow keeps only PaCRISPR source download rules and writes to the
current project raw-data layout.
"""

rule all:
    input:
        "data/raw/pacrispr/PaCRISPR_Training_Dataset.zip",
        "data/raw/pacrispr/PaCRISPR_Independent_Dataset.zip",
        "data/raw/pacrispr/PaCRISPR_Case_Study.zip",


rule download_pacrispr_20201029:
    """Download PaCRISPR datasets (legacy source used on 2020-10-29)."""
    params:
        url="https://pacrispr.erc.monash.edu/static/download"
    output:
        train="data/raw/pacrispr/PaCRISPR_Training_Dataset.zip",
        independent="data/raw/pacrispr/PaCRISPR_Independent_Dataset.zip",
        case_study="data/raw/pacrispr/PaCRISPR_Case_Study.zip",
    shell:
        r"""
        mkdir -p data/raw/pacrispr
        curl -Lf -o {output.train} {params.url}/PaCRISPR_Training_Dataset.zip
        curl -Lf -o {output.independent} {params.url}/PaCRISPR_Independent_Dataset.zip
        curl -Lf -o {output.case_study} {params.url}/PaCRISPR_Case_Study.zip
        """
