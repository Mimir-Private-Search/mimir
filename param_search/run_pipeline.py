"""
run_pipeline.py

Runs find_precise_q.py for one (LAMBDA_min, N, l, rho, C_FIXED)
configuration, then selects the best candidate from the results it wrote
and prints it plus a ready-to-paste LaTeX row fragment covering offline
upload, online upload, online download, and online total communication.

find_precise_q.py takes --lambda-min / --N / --l / --rho / --c and
organizes its output into results/<config_name>_precise/ as it runs.

Communication sizes use binary prefixes (KiB/MiB). --unit picks the unit
for the xlsx table and the console output (default MiB).

--n and --q-62bit only restrict which parameter sets are considered when
selecting the best one for the console output; the xlsx table and plot
always contain every parameter set.

Usage:
    python -m param_search.run_pipeline --l 384 --rho 3 [--lambda-min 128]
        [--N 3213835] [--c 1280] [--unit {MiB,KiB}] [--n {2048,4096}]
        [--q-62bit]

To find the cluster count to pass as --c in the first place, see
find_best_c.py.
"""

import argparse
import json
import math
import os
import shutil
import subprocess

from param_search import compare_params
from param_search.naming import config_dir_name

BASE_DIR = os.path.dirname(os.path.abspath(__file__))   # .../param_search
REPO_ROOT = os.path.dirname(BASE_DIR)                     # parent of param_search/, so
                                                            # `-m param_search.X` resolves
FLAT_RESULTS_DIR = os.path.join(BASE_DIR, "results")

N_LATTICE_CHOICES = [2048, 4096]
Q_BITS_LIMIT = 62


# ---------------------------------------------------------------------------
# Pure logic -- unchanged from the previous version, kept separate from the
# orchestration below so it can be tested directly.
# ---------------------------------------------------------------------------

def select_best(precise_dir, unit=compare_params.DEFAULT_UNIT, n=None, q_62bit=False):
    """Returns (best_filename, raw_json_dict) for the candidate with
    smallest online total communication, tie-broken by smallest
    online_client_comp. Only candidates with n_LATTICE_DIMENSION == n (if
    given) and q_CIPHERTEXT_MODULUS < 2^62 (if q_62bit) are considered.
    Also runs compare_params' own xlsx/plot generation on the folder --
    over all candidates, unfiltered -- as a side effect, same as invoking
    it directly."""
    df = compare_params.load_raw(precise_dir)
    df = compare_params.add_derived_columns(df, unit)

    out_prefix = os.path.basename(os.path.normpath(precise_dir))
    compare_params.write_xlsx(df, os.path.join(precise_dir, f"{out_prefix}.xlsx"), unit)
    compare_params.make_tradeoff_plot(df, os.path.join(precise_dir, f"{out_prefix}_tradeoff.png"), unit)

    df = df.copy()
    if n is not None:
        df = df[df["n_LATTICE_DIMENSION"] == n]
    if q_62bit:
        df = df[df["q_CIPHERTEXT_MODULUS"].map(lambda q: int(q) < 2 ** Q_BITS_LIMIT)]
    df["_tie_break"] = df["online_client_comp"].map(compare_params.to_float)
    df = df.sort_values([compare_params.total_comm_column(unit), "_tie_break"])

    if df.empty:
        raise SystemExit(
            f"No candidates found in {precise_dir} "
            f"(filters: n={n if n is not None else 'any'}, q < 2^{Q_BITS_LIMIT}: {q_62bit})"
        )

    best_filename = df.iloc[0]["_file"]
    with open(os.path.join(precise_dir, best_filename)) as f:
        best_data = json.load(f)

    return best_filename, best_data


def sci_to_latex(value_str):
    """'1.7e+06' -> '$1.7\\times10^{6}$'"""
    mantissa, exp_str = str(value_str).split("e")
    exponent = int(exp_str)
    return f"${mantissa}\\times10^{{{exponent}}}$"


def dfr_to_latex(dfr_str, decimals=0):
    """'7.2e-62' -> '$2^{-203.1}$' (power-of-two form)."""
    exponent = math.log2(float(dfr_str))
    return f"$2^{{{exponent:.{decimals}f}}}$"


def with_sizes_in_unit(data, unit):
    """Copy of a result dict with its size fields re-expressed in unit."""
    data = dict(data)
    for field in compare_params.SIZE_FIELDS:
        if field in data:
            data[field] = compare_params.format_size(compare_params.to_float(data[field]), unit)
    return data


def build_latex_row(data, unit=compare_params.DEFAULT_UNIT):
    """4 cells: offline upload, online upload, online download, online
    total (upload+download), all in the given unit -- joined with '&' and
    ending in a trailing '&' rather than '\\\\', since this is meant to be
    pasted into a larger existing table row alongside other columns you
    fill in by hand. offline upload gets a trailing \\text{*} (incurred
    once)."""
    offline_kib = compare_params.to_float(data["offline_upload"])
    upload_kib = compare_params.to_float(data["online_upload_size"])
    download_kib = compare_params.to_float(data["online_download_size"])
    total_kib = upload_kib + download_kib

    cells = [
        f"{compare_params.format_size(offline_kib, unit)}\\text{{*}}",
        compare_params.format_size(upload_kib, unit),
        compare_params.format_size(download_kib, unit),
        compare_params.format_size(total_kib, unit),
    ]
    return " & ".join(cells) + " &"


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def run_stage(cmd, label):
    print(f"\n{'=' * 70}\n{label}\n{'=' * 70}")
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, cwd=REPO_ROOT, check=True)


def run(lambda_min, N, l, rho, c, unit=compare_params.DEFAULT_UNIT, n=None, q_62bit=False):
    name = config_dir_name(l, rho, c)
    precise_dir = os.path.join(FLAT_RESULTS_DIR, f"{name}_precise")
    selected_dir = os.path.join(FLAT_RESULTS_DIR, "selected_parameter_sets")

    p_cmd = [
        "sage", "-python", "-m", "param_search.find_precise_q",
        "--lambda-min", str(lambda_min), "--N", str(N),
        "--l", str(l), "--rho", str(rho),
    ]
    if c is not None:
        p_cmd += ["--c", str(c)]
    run_stage(p_cmd, "STEP 1: find_precise_q")

    print(f"\n{'=' * 70}\nSTEP 2: Comparing and selecting\n{'=' * 70}")
    if not os.path.isdir(precise_dir) or not any(
        f.endswith(".json") for f in os.listdir(precise_dir)
    ):
        raise SystemExit(f"No .json files in {precise_dir} -- something went wrong upstream.")

    best_filename, best_data = select_best(precise_dir, unit, n, q_62bit)
    print(f"Selected: {best_filename}")
    print(f"  (smallest {compare_params.total_comm_column(unit)}, "
          f"tie-break: smallest online_client_comp)")
    print(f"  (considered: n = {n if n is not None else 'any'}, "
          f"q {'< 2^' + str(Q_BITS_LIMIT) if q_62bit else 'unrestricted'})")

    os.makedirs(selected_dir, exist_ok=True)
    dest = os.path.join(selected_dir, best_filename)
    shutil.copy(os.path.join(precise_dir, best_filename), dest)
    print(f"Copied selected result to {dest}")

    print(f"\n{'=' * 70}\nSelected parameter set (sizes in {unit})\n{'=' * 70}")
    print(json.dumps(with_sizes_in_unit(best_data, unit), indent=4))

    print(f"\n{'=' * 70}\nLaTeX row fragment (offline upload / online upload / online download / online total)\n{'=' * 70}")
    print(build_latex_row(best_data, unit))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lambda-min", type=int, default=128, dest="lambda_min")
    ap.add_argument("--N", type=int, default=3213835, dest="N")
    ap.add_argument("--l", type=int, required=True, dest="l")
    ap.add_argument("--rho", type=int, required=True, dest="rho")
    ap.add_argument("--c", type=int, default=None, dest="c")
    ap.add_argument(
        "--unit", choices=compare_params.OUTPUT_UNITS, default=compare_params.DEFAULT_UNIT,
        dest="unit",
        help=f"Unit for communication sizes in the xlsx table and console "
             f"output (default {compare_params.DEFAULT_UNIT})",
    )
    ap.add_argument(
        "--n", type=int, choices=N_LATTICE_CHOICES, default=None, dest="n_lattice",
        help="Only consider parameter sets with this lattice dimension when "
             "selecting the best one (xlsx table is unaffected)",
    )
    ap.add_argument(
        "--q-62bit", action="store_true", dest="q_62bit",
        help=f"Only consider parameter sets with q < 2^{Q_BITS_LIMIT} when "
             f"selecting the best one (xlsx table is unaffected)",
    )
    args = ap.parse_args()

    run(args.lambda_min, args.N, args.l, args.rho, args.c,
        args.unit, args.n_lattice, args.q_62bit)


if __name__ == "__main__":
    main()
