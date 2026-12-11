"""
search_quality_parameters.py

This script sweeps over a list of values for an accuracy parameter (either number of clusters, embedding length or
embeddign precision) calculates the mrr for this configuration.
This is done by changing tha value of the parameters.py file, and then running `local_orchestrator.py` followed by
`benchmark_search_quality.py` in a subprocess, saving their logs to a file in search_quality_results/ and finally
iterating over all rssults and printing a summary of all found MRR values. This is why evaluation time can be saved, by
commenting out some steps (especially embeddign generation) in `local_orchestrator.py`, as those are rerun several times.

To run this, comment out the two parameters in main, that you do not want to sweep over.
Then enter the values you want to evaluate in the list of the corresponding function:

def find_best_cluster_num():
    cluster_values = [<c1>, <c2>, <c3>]

or

def find_best_pca_dimension(cosine_similarity=NORMALIZED_EMBEDDINGS):
    pca_values = [32, 64, 96, 128, 160, 192, 224, 256, 288, 384, 416, 448, 512, 576, 640, 724, 786]

or

def find_best_embedding_precision(cosine_similarity=NORMALIZED_EMBEDDINGS):
    precision_values = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
    precision_values = [2, 4, 8, 12, 16]

"""

import subprocess
import re
from pathlib import Path

from wikiQA.parameters import (CLUSTERS_OUTPUT_DIR, EMBEDDING_OUTPUT_DIR, PCA_MRL_DIMENSION, QUALITY_BENCHMARK_DIR, \
                               DATASET_LABEL, EMBEDDING_MODEL_LABEL, DOUBLE_ASSIGNMENT_PERCENT, NORMALIZED_EMBEDDINGS,
                               EMBEDDING_DIMENSION, \
                               EMBEDDING_PRECISION, PCA_REDUCTION, MRL_TRUNCATION)

PARAM_FILE = "wikiQA/parameters.py"
OUTPUT_DIR = Path(QUALITY_BENCHMARK_DIR)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLUSTER_STATS_PATTERN = re.compile(
    r"Max cluster size \(padding target\):\s*(\d+).*?"
    r"The average distortion to\s*([0-9.]+)\s*is:\s*([0-9.]+)",
    re.DOTALL
)


def extract_cluster_stats(content):
    """
    Parses the max cluster size / perfect size / average distortion block
    from a log file's content. Returns a dict or None if not found.
    """
    match = CLUSTER_STATS_PATTERN.search(content)
    if not match:
        return None

    max_cluster_size = int(match.group(1))
    perfect_size = float(match.group(2))
    avg_distortion = float(match.group(3))
    diff = max_cluster_size - perfect_size

    return {
        "max_cluster_size": max_cluster_size,
        "perfect_size": perfect_size,
        "avg_distortion": avg_distortion,
        "diff": diff,
    }


def get_reduction_mode():
    """
    Reads the current reduction mode from parameters.py values and returns:
      - reduction_label: short tag used in filenames, e.g. "PCA" or "MRL"
      - reduction_word:  the exact word printed in the console output, e.g.
                          "PCA-reduction" or "MRL-truncated"
    """
    assert PCA_REDUCTION != MRL_TRUNCATION, "Exactly one of PCA_REDUCTION / MRL_TRUNCATION must be True"

    if PCA_REDUCTION:
        return "PCA", "PCA-reduced"
    else:
        return "MRL", "MRL-truncated"


def update_cluster_parameters(num_clusters, num_fine_clusters):
    with open(PARAM_FILE, "r") as f:
        content = f.read()

    # replace NUM_CLUSTERS
    content = re.sub(
        r"NUM_CLUSTERS\s*=\s*\d+",
        f"NUM_CLUSTERS = {num_clusters}",
        content
    )

    # replace NUM_FINE_CLUSTERS
    content = re.sub(
        r"NUM_FINE_CLUSTERS\s*=\s*\d+",
        f"NUM_FINE_CLUSTERS = {num_fine_clusters}",
        content
    )

    with open(PARAM_FILE, "w") as f:
        f.write(content)


def run_clusters_experiment(num_clusters, num_fine_clusters):
    reduction_label, _ = get_reduction_mode()

    print(f"\n=== Running experiment: SUP={num_clusters}, SUB={num_fine_clusters} [{reduction_label}] ===")

    update_cluster_parameters(num_clusters, num_fine_clusters)

    log_file = OUTPUT_DIR / f"search_SUP{num_clusters}_SUB{num_fine_clusters}_{reduction_label}.txt"

    with open(log_file, "w") as log:

        # Run clustering pipeline
        print("=== RUNNING local_orchestrator.py ===\n\n")
        log.write("=== RUNNING local_orchestrator.py ===\n\n")
        process1 = subprocess.run(
            ["python", "-m", "wikiQA.local_orchestrator"],
            stdout=log,
            stderr=log,
            text=True
        )

        if process1.returncode != 0:
            log.write(f"\nERROR: local_orchestrator failed with code {process1.returncode}\n")
            return

        print("\n\n=== RUNNING benchmark_search_quality.py ===\n\n")
        log.write("\n\n=== RUNNING benchmark_search_quality.py ===\n\n")

        # Run benchmark
        process2 = subprocess.run(
            ["python", "-m", "wikiQA.benchmark_search_quality", "clustering", "clustering_and_pca",
             "clustering_and_pca_and_quant"],
            stdout=log,
            stderr=log,
            text=True
        )

        if process2.returncode != 0:
            log.write(f"\nERROR: benchmark failed with code {process2.returncode}\n")
            return

        # delete files
        process3 = subprocess.run(
            ["rm", "-rf",
             f"documents_dataset/{DATASET_LABEL}_clusters_{EMBEDDING_MODEL_LABEL}_SUPC{num_clusters}_SUBC{num_fine_clusters}_DOUBLEASSIGN{DOUBLE_ASSIGNMENT_PERCENT}"],
            stdout=log,
            stderr=log,
            text=True
        )

        if process3.returncode != 0:
            log.write(f"\nERROR: benchmark failed with code {process2.returncode}\n")
            return

    print(f"Finished → results saved to {log_file}")


def find_best_cluster_num():
    cluster_values = [2, 3]
    fine_cluster_values = [
        40]  # You do not need to provide a list here. Just set some value, that is higher than all values in cluster_values

    reduction_label, reduction_word = get_reduction_mode()

    for c in cluster_values:
        for fc in fine_cluster_values:
            if fc < c:
                continue
            run_clusters_experiment(c, fc)

    reduction_fragment = f"{PCA_MRL_DIMENSION}-{reduction_word}"

    levels = [
        ("Clustering", re.compile(
            r"sup(\d+)-sub(\d+)-multi\d+-clustering,\s*\d+\s*cluster elements,\s*"
            r"[0-9.]+\s*average cluster element,\s*[0-9.]+-avg-size-waste\).*?:\s*([0-9.]+)")),
        (f"Clustering + {reduction_label}-{PCA_MRL_DIMENSION}", re.compile(
            r"sup(\d+)-sub(\d+)-multi\d+-clustering,\s*\d+\s*cluster elements,\s*"
            r"[0-9.]+\s*average cluster element,\s*[0-9.]+-avg-size-waste,\s*"
            rf"{re.escape(reduction_fragment)}\).*?:\s*([0-9.]+)")),
        (f"Clustering + {reduction_label}-{PCA_MRL_DIMENSION} + Quant-{EMBEDDING_PRECISION} bits", re.compile(
            r"sup(\d+)-sub(\d+)-multi\d+-clustering,\s*\d+\s*cluster elements,\s*"
            r"[0-9.]+\s*average cluster element,\s*[0-9.]+-avg-size-waste,\s*"
            rf"{re.escape(reduction_fragment)},\s*"
            rf"embedding {re.escape(str(EMBEDDING_PRECISION))} bits\).*?:\s*([0-9.]+)")),
    ]

    # Collect results per level: { level_name: [(sup, sub, mrr, fname, stats), ...] }
    level_results = {name: [] for name, _ in levels}

    for file in OUTPUT_DIR.glob(f"search_SUP*_SUB*_{reduction_label}.txt"):
        with open(file, "r") as f:
            content = f.read()

        fname_match = re.search(r"SUP(\d+)_SUB(\d+)", file.name)
        file_sup = int(fname_match.group(1)) if fname_match else 0
        file_sub = int(fname_match.group(2)) if fname_match else 0

        stats = extract_cluster_stats(content)

        for level_name, pattern in levels:
            match = pattern.search(content)
            if not match:
                continue

            if level_name == "Baseline":
                mrr = float(match.group(1))
                sup, sub = file_sup, file_sub
            else:
                sup = int(match.group(1))
                sub = int(match.group(2))
                mrr = float(match.group(3))

            level_results[level_name].append((sup, sub, mrr, file.name, stats))

    # Print one block per level, sorted by MRR
    for level_name, _ in levels:
        entries = level_results[level_name]
        entries.sort(key=lambda x: x[2], reverse=True)

        print(f"\n=== {level_name} [{reduction_label}] (sorted by MRR) ===\n")

        if not entries:
            print("  (no results found)")
            continue

        for sup, sub, mrr, fname, stats in entries:
            if stats:
                stats_str = (
                    f"MaxClusterSize={stats['max_cluster_size']:5d}, "
                    f"PerfectSize={stats['perfect_size']:.1f}, "
                    f"AvgDistortion={stats['avg_distortion']:.1f}, "
                    f"Diff={stats['diff']:.1f}"
                )
            else:
                stats_str = "MaxClusterSize=N/A, PerfectSize=N/A, AvgDistortion=N/A, Diff=N/A"

            print(f"  SUP={sup:3d}, SUB={sub:4d} → MRR={mrr:.4f}   {stats_str}   ({fname})")

        best = entries[0]
        best_stats = best[4]
        if best_stats:
            best_stats_str = (
                f"MaxClusterSize={best_stats['max_cluster_size']}, "
                f"PerfectSize={best_stats['perfect_size']:.1f}, "
                f"AvgDistortion={best_stats['avg_distortion']:.1f}, "
                f"Diff={best_stats['diff']:.1f}"
            )
        else:
            best_stats_str = "MaxClusterSize=N/A, PerfectSize=N/A, AvgDistortion=N/A, Diff=N/A"

        print(f"\n  ★ Best [{reduction_label}]: SUP={best[0]}, SUB={best[1]} → MRR={best[2]:.4f}   {best_stats_str}")


### PCA / MRL dimension tests:
def update_pca_parameter(pca_dim):
    with open(PARAM_FILE, "r") as f:
        content = f.read()

    content = re.sub(
        r"PCA_MRL_DIMENSION\s*=\s*\d+",
        f"PCA_MRL_DIMENSION = {pca_dim}",
        content
    )

    with open(PARAM_FILE, "w") as f:
        f.write(content)


def run_pca_experiment(pca_dim, cosine_similarity=True):
    reduction_label, _ = get_reduction_mode()

    print(f"\n=== Running {reduction_label} experiment: dim={pca_dim} ===")

    update_pca_parameter(pca_dim)

    log_file = OUTPUT_DIR / f"search_{reduction_label}{pca_dim}.txt"

    with open(log_file, "w") as log:

        print("=== RUNNING local_orchestrator.py ===")
        log.write("=== RUNNING local_orchestrator.py ===\n\n")

        process1 = subprocess.run(
            ["python", "-m", "wikiQA.local_orchestrator"],
            stdout=log,
            stderr=log,
            text=True
        )

        if process1.returncode != 0:
            log.write(f"\nERROR: local_orchestrator failed with code {process1.returncode}\n")
            return

        print("=== RUNNING benchmark_search_quality.py ===")
        log.write("\n\n=== RUNNING benchmark_search_quality.py ===\n\n")

        process2 = subprocess.run(
            ["python", "-m", "wikiQA.benchmark_search_quality", "pca"],
            stdout=log,
            stderr=log,
            text=True
        )

        if process2.returncode != 0:
            log.write(f"\nERROR: benchmark failed with code {process2.returncode}\n")
            return

        # delete files
        process3 = subprocess.run(
            [
                "rm",
                f"{EMBEDDING_OUTPUT_DIR}/all_{pca_dim}_pca_reduced_{'normalized_' if cosine_similarity else ''}embeddings_stacked.dat"
            ],
            stdout=log,
            stderr=log,
            text=True
        )

        if process3.returncode != 0:
            log.write(f"\nERROR: benchmark failed with code {process3.returncode}\n")
            return

        # delete files
        process4 = subprocess.run(
            [
                "rm",
                f"{EMBEDDING_OUTPUT_DIR}/all_quantized_{pca_dim}_pca_reduced_{'normalized_' if cosine_similarity else ''}embeddings_stacked.dat"
            ],
            stdout=log,
            stderr=log,
            text=True
        )

        if process4.returncode != 0:
            log.write(f"\nERROR: benchmark failed with code {process4.returncode}\n")
            return

    print(f"Finished → results saved to {log_file}")


def find_best_pca_dimension(cosine_similarity=NORMALIZED_EMBEDDINGS):
    pca_values = [32, 64, 96, 128, 160, 192, 224, 256, 288, 384, 416, 448, 512, 576, 640, 724, 786]

    reduction_label, reduction_word = get_reduction_mode()

    # run experiments
    for pca in pca_values:
        if pca > EMBEDDING_DIMENSION:
            print(f"Skipping dimension {pca}, because model dimension is only {EMBEDDING_DIMENSION}")
            continue
        run_pca_experiment(pca, cosine_similarity=cosine_similarity)

    # parse results — match e.g. "192-PCA-reduction)" or "192-MRL-truncated)"
    pattern = re.compile(rf"(\d+)-{re.escape(reduction_word)}\).*?:\s*([0-9.]+)")

    results = []

    for file in OUTPUT_DIR.glob(f"search_{reduction_label}*.txt"):
        with open(file, "r") as f:
            content = f.read()

        match = pattern.search(content)

        if match:
            pca_dim = int(match.group(1))
            mrr = float(match.group(2))

            results.append((pca_dim, mrr, file.name))

    # sort by best MRR
    results.sort(key=lambda x: x[1], reverse=True)

    print(f"\n=== {reduction_label} Results (sorted by MRR) ===\n")

    for pca_dim, mrr, fname in results:
        print(f"{reduction_label}={pca_dim:4d} → MRR={mrr:.4f}   ({fname})")

    if results:
        best = results[0]
        print(f"\n=== BEST {reduction_label} DIMENSION ===")
        print(f"{reduction_label}={best[0]} → MRR={best[1]:.4f}")


# Embedding precision
def update_embedding_precision(precision):
    with open(PARAM_FILE, "r") as f:
        content = f.read()

    content = re.sub(
        r"EMBEDDING_PRECISION\s*=\s*\d+",
        f"EMBEDDING_PRECISION = {precision}",
        content
    )

    with open(PARAM_FILE, "w") as f:
        f.write(content)


def run_precision_experiment(precision, cosine_similarity=True):
    reduction_label, _ = get_reduction_mode()

    print(f"\n=== Running Precision experiment: PREC={precision} [{reduction_label}] ===")

    update_embedding_precision(precision)

    log_file = OUTPUT_DIR / f"search_PREC{precision}_{reduction_label}.txt"

    with open(log_file, "w") as log:

        print("=== RUNNING local_orchestrator.py ===")
        log.write("=== RUNNING local_orchestrator.py ===\n\n")

        process1 = subprocess.run(
            ["python", "-m", "wikiQA.local_orchestrator"],
            stdout=log,
            stderr=log,
            text=True
        )

        if process1.returncode != 0:
            log.write(f"\nERROR: local_orchestrator failed with code {process1.returncode}\n")
            return

        print("=== RUNNING benchmark_search_quality.py ===")
        log.write("\n\n=== RUNNING benchmark_search_quality.py ===\n\n")

        process2 = subprocess.run(
            ["python", "-m", "wikiQA.benchmark_search_quality", "pca_and_quant"],
            stdout=log,
            stderr=log,
            text=True
        )

        if process2.returncode != 0:
            log.write(f"\nERROR: benchmark failed with code {process2.returncode}\n")
            return

        # NOTE: same "pca_reduced" filename caveat as in run_pca_experiment above.
        process3 = subprocess.run(
            [
                "rm",
                f"{EMBEDDING_OUTPUT_DIR}/all_{PCA_MRL_DIMENSION}_pca_reduced_{'normalized_' if cosine_similarity else ''}embeddings_stacked.dat"
            ],
            stdout=log,
            stderr=log,
            text=True
        )

        if process3.returncode != 0:
            log.write(f"\nERROR: benchmark failed with code {process2.returncode}\n")
            return

        # delete files
        process3 = subprocess.run(
            [
                "rm",
                f"{EMBEDDING_OUTPUT_DIR}/all_quantized_{PCA_MRL_DIMENSION}_pca_reduced_{'normalized_' if cosine_similarity else ''}embeddings_stacked.dat"
            ],
            stdout=log,
            stderr=log,
            text=True
        )

        if process3.returncode != 0:
            log.write(f"\nERROR: benchmark failed with code {process2.returncode}\n")
            return

    print(f"Finished → results saved to {log_file}")


def find_best_embedding_precision(cosine_similarity=NORMALIZED_EMBEDDINGS):
    precision_values = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]

    reduction_label, reduction_word = get_reduction_mode()

    # run experiments
    for p in precision_values:
        run_precision_experiment(p, cosine_similarity)

    # parse results — match the "<dim>-<PCA-reduction|MRL-truncated>, embedding <n> bits)" line
    pattern = re.compile(
        rf"{PCA_MRL_DIMENSION}-{re.escape(reduction_word)},\s*embedding\s*(\d+)\s*bits\).*?:\s*([0-9.]+)"
    )

    results = []

    for file in OUTPUT_DIR.glob(f"search_PREC*_{reduction_label}.txt"):
        with open(file, "r") as f:
            content = f.read()

        match = pattern.search(content)

        if match:
            precision = int(match.group(1))
            mrr = float(match.group(2))

            results.append((precision, mrr, file.name))

    # sort by best MRR
    results.sort(key=lambda x: x[1], reverse=True)

    print(f"\n=== Precision Results [{reduction_label}] (sorted by MRR) ===\n")

    for precision, mrr, fname in results:
        print(f"PREC={precision:2d} → MRR={mrr:.4f}   ({fname})")

    if results:
        best = results[0]
        print(f"\n=== BEST PRECISION [{reduction_label}] ===")
        print(f"PREC={best[0]} → MRR={best[1]:.4f}")


if __name__ == "__main__":
    # find_best_pca_dimension()

    # find_best_embedding_precision()

    find_best_cluster_num()
