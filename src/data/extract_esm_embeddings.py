#!/usr/bin/env python3
"""Extract mean-pooled ESM embeddings from protein FASTA files."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import esm
import torch
from Bio import SeqIO
from Bio.SeqRecord import SeqRecord


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------

MODEL_REGISTRY: dict[str, dict[str, int | str]] = {
    "esm1b_650m": {"pretrained": "esm1b_t33_650M_UR50S", "repr_layer": 33},
    "esm2_650m": {"pretrained": "esm2_t33_650M_UR50D", "repr_layer": 33},
    "esm2_3b": {"pretrained": "esm2_t36_3B_UR50D", "repr_layer": 36},
}


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def parse_fasta(path: Path) -> list[SeqRecord]:
    with path.open("r", encoding="utf-8") as handle:
        return list(SeqIO.parse(handle, "fasta"))


def load_sequences(fasta_paths: list[Path]) -> list[tuple[str, str]]:
    """Load sequences from multiple FASTA files, checking for duplicate IDs."""
    sequences: list[tuple[str, str]] = []
    seen_ids: set[str] = set()

    for path in fasta_paths:
        records = parse_fasta(path)
        for record in records:
            if record.id in seen_ids:
                raise RuntimeError(f"Duplicate sequence ID: {record.id}")
            seen_ids.add(record.id)
            sequences.append((record.id, str(record.seq)))

    return sequences


# ---------------------------------------------------------------------------
# Batching
# ---------------------------------------------------------------------------

def make_batches(
    sequences: list[tuple[str, str]],
    token_budget: int,
) -> list[list[tuple[str, str]]]:
    """Group sequences into batches respecting the token budget.

    Sequences are sorted by length (descending) and greedily packed so that
    ``max_len_in_batch * (batch_size + 1) <= token_budget``.
    """
    sorted_seqs = sorted(sequences, key=lambda s: -len(s[1]))

    batches: list[list[tuple[str, str]]] = []
    current_batch: list[tuple[str, str]] = []
    current_max_len = 0

    for seq_id, seq_str in sorted_seqs:
        seq_len = len(seq_str)
        new_max = max(current_max_len, seq_len)
        new_size = len(current_batch) + 1

        if new_max * (new_size + 1) <= token_budget:
            current_batch.append((seq_id, seq_str))
            current_max_len = new_max
        else:
            if current_batch:
                batches.append(current_batch)
            current_batch = [(seq_id, seq_str)]
            current_max_len = seq_len

    if current_batch:
        batches.append(current_batch)

    return batches


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

def extract_embeddings(
    sequences: list[tuple[str, str]],
    model_name: str,
    token_budget: int,
    device: str,
) -> dict[str, torch.Tensor]:
    """Extract mean-pooled embeddings for all sequences using the given ESM model."""
    info = MODEL_REGISTRY[model_name]
    pretrained_name = str(info["pretrained"])
    repr_layer = int(info["repr_layer"])

    print(f"Loading model: {pretrained_name}")
    model, alphabet = getattr(esm.pretrained, pretrained_name)()
    model = model.eval().to(device)
    batch_converter = alphabet.get_batch_converter()

    batches = make_batches(sequences, token_budget)
    print(f"Sequences: {len(sequences)}, Batches: {len(batches)}")

    result: dict[str, torch.Tensor] = {}

    with torch.no_grad():
        for batch_idx, batch in enumerate(batches):
            # batch_converter expects list of (label, seq) tuples
            batch_labels, batch_strs, batch_tokens = batch_converter(batch)
            batch_tokens = batch_tokens.to(device)

            outputs = model(batch_tokens, repr_layers=[repr_layer])
            token_reps = outputs["representations"][repr_layer]

            for i, (seq_id, seq_str) in enumerate(batch):
                # Mean pool over actual sequence tokens (exclude BOS and EOS)
                embedding = token_reps[i, 1 : len(seq_str) + 1, :].mean(0).cpu()
                result[seq_id] = embedding

            print(
                f"  Batch {batch_idx + 1}/{len(batches)}: "
                f"{len(batch)} seqs, max_len={max(len(s) for _, s in batch)}"
            )

    return result


# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------

def write_metadata(
    path: Path,
    model_name: str,
    n_sequences: int,
    embedding_dim: int,
    source_fastas: list[str],
    token_budget: int,
    device: str,
) -> None:
    info = MODEL_REGISTRY[model_name]
    metadata = {
        "model_name": model_name,
        "pretrained": info["pretrained"],
        "repr_layer": info["repr_layer"],
        "n_sequences": n_sequences,
        "embedding_dim": embedding_dim,
        "source_fastas": source_fastas,
        "token_budget": token_budget,
        "device": device,
        "extraction_timestamp": datetime.now(timezone.utc).isoformat(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)
        fh.write("\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fasta", type=Path, nargs="+", required=True)
    p.add_argument(
        "--model-name",
        type=str,
        required=True,
        choices=list(MODEL_REGISTRY.keys()),
    )
    p.add_argument("--output-pt", type=Path, required=True)
    p.add_argument("--output-metadata", type=Path, required=True)
    p.add_argument("--token-budget", type=int, default=8192)
    p.add_argument("--device", type=str, default="cuda")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.time()

    # Load sequences
    sequences = load_sequences(args.fasta)
    print(f"Loaded {len(sequences)} sequences from {len(args.fasta)} FASTA file(s)")

    # Extract embeddings
    result = extract_embeddings(
        sequences, args.model_name, args.token_budget, args.device
    )

    # ID integrity check
    input_ids = {seq_id for seq_id, _ in sequences}
    if set(result.keys()) != input_ids:
        raise RuntimeError(
            f"ID mismatch: input={len(input_ids)}, output={len(result)}"
        )

    # Save embeddings
    args.output_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(result, args.output_pt)

    # Save metadata
    sample_key = next(iter(result))
    embedding_dim = result[sample_key].shape[0]
    write_metadata(
        args.output_metadata,
        model_name=args.model_name,
        n_sequences=len(result),
        embedding_dim=embedding_dim,
        source_fastas=[str(p) for p in args.fasta],
        token_budget=args.token_budget,
        device=args.device,
    )

    elapsed = time.time() - t0
    print(f"Done: {len(result)} embeddings, dim={embedding_dim}")
    print(f"Saved: {args.output_pt}")
    print(f"Metadata: {args.output_metadata}")
    print(f"Elapsed: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
