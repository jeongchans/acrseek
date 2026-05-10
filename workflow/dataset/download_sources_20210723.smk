"""Download-only workflow migrated from legacy 20210723 Snakefile.

This workflow keeps only source data download rules and writes to the
current project raw-data layout.
"""

rule all:
    input:
        "data/raw/anticrisprdb/dataset1.csv",
        "data/raw/anticrisprdb/dataset2.csv",
        "data/raw/anticrisprdb/dataset3.csv",
        "data/raw/anticrisprdb/proteinSequence_V2.2.faa",
        "data/raw/phasterdb/prophage_virus.fa",


rule download_anticrisprdb_20210723:
    """Download anti-CRISPRdb datasets (legacy source used on 2021-07-23)."""
    params:
        url="http://guolab.whu.edu.cn/anti-CRISPRdb/dataset"
    output:
        dataset1="data/raw/anticrisprdb/dataset1.csv",
        dataset2="data/raw/anticrisprdb/dataset2.csv",
        dataset3="data/raw/anticrisprdb/dataset3.csv",
        protein="data/raw/anticrisprdb/proteinSequence_V2.2.faa",
    shell:
        r"""
        mkdir -p data/raw/anticrisprdb
        curl -Lf -o {output.dataset1} {params.url}/dataset1.csv
        curl -Lf -o {output.dataset2} {params.url}/dataset2.csv
        curl -Lf -o {output.dataset3} {params.url}/dataset3.csv
        curl -Lf -o {output.protein} {params.url}/proteinSequence_V2.2.faa
        """


rule download_phasterdb_20210723:
    """Download PHASTERdb prophage/virus dataset (legacy source used on 2021-07-23)."""
    params:
        url="https://phaster.ca/downloads"
    output:
        "data/raw/phasterdb/prophage_virus.fa"
    shell:
        r"""
        mkdir -p data/raw/phasterdb
        curl -Lf -o {output} {params.url}/prophage_virus.db
        """
