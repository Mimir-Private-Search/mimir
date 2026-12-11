"""
find_best_c.py

For one (l, rho, N), finds the cluster count C minimizing online
communication (upload + download), by running the full search -- the
(r, B_RGSW, B_RLWE) choice, the precise prime q, and every cost -- at
every C in [1, C_sat].

Why C_sat = ceil(N/n) is the upper bound: it's the smallest C at which the
per-cluster download count ceil(N/(n*C)) reaches its floor of 1. Past that
point download cost is flat while upload keeps growing in C, so no C >
C_sat can be optimal. Without --n, C_sat is computed with n = 2048, the
smaller of the two lattice dimensions and so the larger (safe) bound.

Everything runs in this process: no subprocesses, no result files, no
spreadsheets, no plots -- the sweep only needs the winning number per C,
and writing a JSON, an xlsx and a PNG per candidate is what made the
older sweep scripts slow. A full exhaustive sweep for MS MARCO takes
about a minute.

Runs under a plain Python interpreter (nothing here needs sage): security
levels are read from the secureparams<LAMBDA_min> files, which already
carry the LAMBDA computed for each (n, q, sigma) tuple.

Usage:
    python -m param_search.find_best_c --l 384 --rho 3
    python -m param_search.find_best_c --l 384 --rho 3 --n 2048 --q-62bit
    python -m param_search.find_best_c --l 384 --rho 3 --N 1000000 --unit KiB

Once you have the winning C, run the pipeline at it to produce the result
files and the table:

    python -m param_search.run_pipeline --l 384 --rho 3 --c <best C>
"""

import argparse
import os
from math import log2

from param_search.search_core import (
    DEFAULT_DFR_LIMIT,
    DEFAULT_N_NUM_DOCS,
    Problem,
    best_candidate,
    compute_C_sat,
    load_secure_tuples,
    online_total_comm_bits,
)
from utils import bits_to_unit

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

N_LATTICE_CHOICES = [2048, 4096]
N_LATTICE_MIN = 2048     # smaller of the two, so the larger C_sat bound
Q_BITS_LIMIT = 62
OUTPUT_UNITS = ["MiB", "KiB"]
DEFAULT_UNIT = "MiB"
PROGRESS_EVERY = 25


def sweep(problem, tuples, c_max, max_q_bits=None, progress=True):
    """(best_candidate, curve) over C in [1, c_max], where curve is the
    list of (C, online communication in bits) for every C that produced a
    candidate. Lower communication wins, ties broken by smaller online
    client computation -- the same rule the pipeline selects on."""
    best = None
    best_key = None
    curve = []

    for C in range(1, c_max + 1):
        if progress and (C % PROGRESS_EVERY == 0 or C == c_max):
            print(f"  C={C}/{c_max} ...", end="\r", flush=True)

        candidate = best_candidate(problem, tuples, C, max_q_bits)
        if candidate is None:
            continue

        comm_bits = online_total_comm_bits(candidate.costs)
        curve.append((C, comm_bits))

        key = (comm_bits, candidate.costs['online_client'])
        if best_key is None or key < best_key:
            best, best_key = candidate, key

    if progress:
        print(" " * 40, end="\r")  # clear the progress line
    return best, curve


def print_winner(candidate, unit):
    costs = candidate.costs
    tuple_ = candidate.tuple_
    total = bits_to_unit(online_total_comm_bits(costs), unit)

    print(f"\n{'=' * 62}")
    print(f"Best C = {candidate.C}: {total:.2f} {unit} online communication")
    print(f"{'=' * 62}")
    print(f"  online upload:    {bits_to_unit(costs['online_upload'], unit):.2f} {unit}")
    print(f"  online download:  {bits_to_unit(costs['online_download'], unit):.2f} {unit}")
    print(f"  offline upload:   {bits_to_unit(costs['offline_upload'], unit):.2f} {unit}")
    print(f"  online client comp: {costs['online_client']:.1e}, "
          f"server comp: {costs['online_server']:.1e}")
    print(f"  n={tuple_.n}, q={candidate.q} (2^{log2(candidate.q):.2f}), "
          f"sigma={tuple_.sigma:.2f}, LAMBDA={tuple_.LAMBDA:.2f}")
    print(f"  r={candidate.r}, B_RGSW={costs['B_prime']}, B_RLWE={costs['B_ks']}, "
          f"d_prime={costs['d_prime']}, d_ks={costs['d_ks']}")
    print(f"  DFR={costs['DFR']:.1e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lambda-min", type=int, default=128, dest="lambda_min")
    ap.add_argument("--l", type=int, required=True, dest="l")
    ap.add_argument("--rho", type=int, required=True, dest="rho")
    ap.add_argument(
        "--N", type=int, default=DEFAULT_N_NUM_DOCS, dest="N",
        help=f"Database size (default {DEFAULT_N_NUM_DOCS}, MS MARCO)",
    )
    ap.add_argument(
        "--n", type=int, choices=N_LATTICE_CHOICES, default=None, dest="n_lattice",
        help="Only consider parameter sets with this lattice dimension",
    )
    ap.add_argument(
        "--q-62bit", action="store_true", dest="q_62bit",
        help=f"Only consider parameter sets whose final q is below 2^{Q_BITS_LIMIT}",
    )
    ap.add_argument(
        "--unit", choices=OUTPUT_UNITS, default=DEFAULT_UNIT, dest="unit",
        help=f"Unit for the printed communication sizes (default {DEFAULT_UNIT})",
    )
    ap.add_argument("--dfr-limit", type=float, default=DEFAULT_DFR_LIMIT, dest="dfr_limit")
    ap.add_argument(
        "--c-max", type=int, default=None, dest="c_max",
        help="Stop the sweep at this C instead of at C_sat (for a quick look)",
    )
    ap.add_argument(
        "--print-curve", action="store_true", dest="print_curve",
        help="Also print pgfplots coordinates of communication cost vs C",
    )
    args = ap.parse_args()

    secure_params_dir = os.path.join(BASE_DIR, f"secureparams{args.lambda_min}")
    tuples = load_secure_tuples(secure_params_dir, n=args.n_lattice)
    if not tuples:
        raise SystemExit(
            f"No (n, q, sigma) tuples in {secure_params_dir}"
            + (f" with n={args.n_lattice}" if args.n_lattice is not None else "")
        )

    problem = Problem(l=args.l, rho=args.rho, N=args.N, DFR_limit=args.dfr_limit)
    c_sat = compute_C_sat(args.N, args.n_lattice or N_LATTICE_MIN)
    c_max = min(c_sat, args.c_max) if args.c_max is not None else c_sat
    max_q_bits = Q_BITS_LIMIT if args.q_62bit else None

    print(f"l={args.l}, rho={args.rho}, N={args.N}, DFR_limit={args.dfr_limit:.1e}")
    print(f"{len(tuples)} (n, q, sigma) tuple(s), "
          f"n={args.n_lattice if args.n_lattice is not None else 'any'}, "
          f"q {'< 2^' + str(Q_BITS_LIMIT) if args.q_62bit else 'unrestricted'}")
    print(f"Sweeping C = 1 .. {c_max} (C_sat = {c_sat})")

    best, curve = sweep(problem, tuples, c_max, max_q_bits)

    if best is None:
        raise SystemExit(
            "No feasible parameter set at any C -- every tuple failed the DFR "
            "limit or the filters."
        )

    print_winner(best, args.unit)

    if args.print_curve:
        print(f"\npgfplots coordinates (C, online communication in {args.unit}):")
        for C, comm_bits in curve:
            print(f"    ({C:>8}, {bits_to_unit(comm_bits, args.unit):>10.2f})")

    print(f"\nTo produce the result files and the table at this C:")
    print(f"    python -m param_search.run_pipeline --l {args.l} --rho {args.rho} "
          f"--N {args.N} --c {best.C}")


if __name__ == "__main__":
    main()
