#!/usr/bin/env python3
"""Summarize Stage-2 clustering reports and capture provenance artifacts."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--positive-report", type=Path, required=True)
    parser.add_argument("--negative-report", type=Path, required=True)
    parser.add_argument("--summary-report", type=Path, required=True)
    parser.add_argument("--config-file", type=Path, required=True)
    parser.add_argument("--config-resolved", type=Path, required=True)
    parser.add_argument("--git-commit-hash", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    summary = {
        "positive": json.loads(args.positive_report.read_text(encoding="utf-8")),
        "negative": json.loads(args.negative_report.read_text(encoding="utf-8")),
    }

    args.summary_report.parent.mkdir(parents=True, exist_ok=True)
    args.summary_report.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    args.config_resolved.parent.mkdir(parents=True, exist_ok=True)
    args.config_resolved.write_text(
        args.config_file.read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    commit_hash = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True
    ).strip()
    args.git_commit_hash.parent.mkdir(parents=True, exist_ok=True)
    args.git_commit_hash.write_text(commit_hash + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
