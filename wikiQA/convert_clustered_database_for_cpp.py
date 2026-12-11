#!/usr/bin/env python3
"""
convert_clusters_to_database.py

File format written (see server_db.hpp for the C++ side):
    uint32 magic ('MDB1' = 0x4D444231)
    uint32 num_clusters
    uint32 embedding_length
    uint32[num_clusters] cluster_sizes
    int8[cluster_sizes[c] * embedding_length] for each cluster c, in order
"""

import argparse
import re
import runpy
import struct
import sys
from pathlib import Path
from typing import Optional

import numpy as np

from wikiQA.parameters import CLUSTERS_OUTPUT_DIR, NUM_CLUSTERS, EMBEDDING_PRECISION, \
    CPP_DB_FILES_DIR, DATASET_LABEL, NORMALIZED_EMBEDDINGS, PCA_MRL_DIMENSION, DATASET_NUM_DOCS

MAGIC = 0x4D444231  # 'MDB1'

# Matches both the PCA-reduced case (dimension in the filename) and the
# no-PCA case (dimension absent) -- group(2) is None in the latter.
QUANTIZED_PATTERN = re.compile(
    r"^cluster_(\d+)_embeddings_normalized(?:_(\d+)_pca_reduced)?_quantized\.dat$"
)


def discover_quantized_files(input_dir: Path):
    """Returns {cluster_index: (path, embedding_length_or_None)}."""
    found = {}
    for entry in input_dir.iterdir():
        if not entry.is_file():
            continue
        m = QUANTIZED_PATTERN.match(entry.name)
        if not m:
            continue
        cluster_idx = int(m.group(1))
        embedding_length = int(m.group(2)) if m.group(2) is not None else None
        if cluster_idx in found:
            print(f"ERROR: found two quantized files for cluster {cluster_idx}: "
                  f"{found[cluster_idx][0].name} and {entry.name}", file=sys.stderr)
            sys.exit(1)
        found[cluster_idx] = (entry, embedding_length)
    return found


def verify_contiguous_cluster_indices(found: dict):
    """Enforces {0, 1, ..., N-1} with no gaps or duplicates -- this is the
    concrete check behind 'clusters are not changed'."""
    indices = sorted(found.keys())
    expected = list(range(len(indices)))
    if indices != expected:
        print(f"ERROR: discovered cluster indices {indices} are not the contiguous range "
              f"{expected} -- missing or unexpected cluster file(s)?", file=sys.stderr)
        sys.exit(1)
    return len(indices)


def resolve_embedding_length(found: dict):
    """Prefers the dimension parsed from filenames (more trustworthy than any
    external config, since it can't drift from what's actually on disk).
    Requires every cluster to agree; falls back to --embedding-length only
    if no filename carries a dimension (the no-PCA case)."""
    from_filenames = {embedding_length for _, embedding_length in found.values()}

    if None not in from_filenames:
        if len(from_filenames) != 1:
            print(f"ERROR: clusters disagree on embedding length from their filenames: "
                  f"{sorted(from_filenames)} -- were they processed with different PCA settings?",
                  file=sys.stderr)
            sys.exit(1)
        return from_filenames.pop()

    if len(from_filenames) != 1:
        print("ERROR: some cluster filenames carry a PCA dimension and others don't -- "
              "inconsistent directory, can't safely resolve embedding length.", file=sys.stderr)
        sys.exit(1)


def try_load_quantization_metadata(input_dir: Path):
    """Best-effort: looks for a *quantization_metadata*.npz file in input_dir
    (as produced alongside the quantized .dat files) and returns
    (dtype_str, scale) if found, else (None, None). Not fatal if absent --
    older directories or a different pipeline version might not have it --
    but if present, dtype is validated against what this script assumes
    (int8), since a mismatch there would mean every value in the output
    file is silently wrong, not just imprecise."""
    candidates = list(input_dir.glob("*quantization_metadata*.npz"))
    if not candidates:
        return None, None
    if len(candidates) > 1:
        print(f"WARNING: multiple quantization metadata files found ({[c.name for c in candidates]}), "
              f"using {candidates[0].name}", file=sys.stderr)

    data = np.load(candidates[0], allow_pickle=True)
    dtype_str = str(data["dtype"]) if "dtype" in data else None
    scale = float(data["scale"]) if "scale" in data else None

    if dtype_str is not None and dtype_str != "int8":
        print(f"ERROR: {candidates[0].name} declares dtype='{dtype_str}', but this script assumes int8 -- "
              f"the .dat files would be silently misinterpreted. Aborting rather than produce a wrong "
              f"database.", file=sys.stderr)
        sys.exit(1)

    return dtype_str, scale


def convert_quantized_clusters_to_cpp_readable_file():

    found = discover_quantized_files(Path(CLUSTERS_OUTPUT_DIR))

    num_clusters = verify_contiguous_cluster_indices(found)
    if num_clusters != NUM_CLUSTERS:
        print(f"ERROR: {num_clusters} different cluster files found, but {NUM_CLUSTERS} were expected", file=sys.stderr)
        sys.exit(1)

    embedding_length = resolve_embedding_length(found)
    if embedding_length != PCA_MRL_DIMENSION:
        print(f"ERROR: {embedding_length} was detected found, but {PCA_MRL_DIMENSION} was expected", file=sys.stderr)
        sys.exit(1)

    dtype_str, scale = try_load_quantization_metadata(Path(CLUSTERS_OUTPUT_DIR))
    if dtype_str is not None:
        print(f"Quantization metadata: dtype={dtype_str} (validated), scale={scale}")
    else:
        print("No quantization_metadata*.npz found -- proceeding on the int8 assumption unvalidated.")

    print(f"Discovered {num_clusters} clusters, embedding_length={embedding_length}")

    cluster_arrays = []
    for c in range(num_clusters):
        path, _ = found[c]
        data = np.fromfile(path, dtype=np.int8)
        if data.size % embedding_length != 0:
            print(f"ERROR: {path} has {data.size} int8 values, not divisible by "
                  f"embedding_length={embedding_length}", file=sys.stderr)
            sys.exit(1)
        num_embeddings = data.size // embedding_length
        print(f"  cluster {c}: {path.name} -> {num_embeddings} embeddings")
        cluster_arrays.append(data)

    embedding_precision = EMBEDDING_PRECISION
    if embedding_precision is not None:
        allowed_min = -(2 ** (embedding_precision - 1))
        allowed_max = 2 ** (embedding_precision - 1) - 1
        actual_min = min(int(a.min()) for a in cluster_arrays)
        actual_max = max(int(a.max()) for a in cluster_arrays)
        print(f"EMBEDDING_PRECISION={embedding_precision} allows [{allowed_min}, {allowed_max}]; "
              f"actual data range is [{actual_min}, {actual_max}]")
        if actual_min < allowed_min or actual_max > allowed_max:
            print(f"WARNING: data range exceeds what EMBEDDING_PRECISION={embedding_precision} allows -- "
                  f"the C++ side's validate_value_range will reject this database unless the parameters "
                  f"file used there has a wider (or matching) embedding_precision.", file=sys.stderr)


    output_dir = Path(CPP_DB_FILES_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"db_{DATASET_LABEL}_{DATASET_NUM_DOCS}_l{PCA_MRL_DIMENSION}_rho{EMBEDDING_PRECISION}_c{NUM_CLUSTERS}.mdb"

    with open(output_path, "wb") as f:
        f.write(struct.pack("<I", MAGIC))
        f.write(struct.pack("<I", num_clusters))
        f.write(struct.pack("<I", embedding_length))
        for data in cluster_arrays:
            num_embeddings = data.size // embedding_length
            f.write(struct.pack("<I", num_embeddings))
        for data in cluster_arrays:
            f.write(data.tobytes())

    total_embeddings = sum(len(a) // embedding_length for a in cluster_arrays)
    print(f"\nWrote {output_path} -- {num_clusters} clusters, {total_embeddings} embeddings total, "
          f"{output_path.stat().st_size} bytes")

    if scale is not None:
        import json
        sidecar_path = output_path.with_suffix(output_path.suffix + ".meta.json")
        with open(sidecar_path, "w") as f:
            json.dump({"precision":EMBEDDING_PRECISION, "scale": scale, "dtype": dtype_str, "embedding_length": embedding_length, "normalized":NORMALIZED_EMBEDDINGS}, f, indent=2)
        print(f"Wrote {sidecar_path} with metadata.")
