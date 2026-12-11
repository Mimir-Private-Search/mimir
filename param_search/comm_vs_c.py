"""
comm_vs_c.py

Total online communication (upload + download) at each cluster count in a
given list, printed as pgfplots coordinates -- the data behind the
communication-cost-vs-cluster-count plot.

For each C, the same search the pipeline runs: pick (r, B_RGSW, B_RLWE),
shrink q to the smallest prime that still satisfies the DFR limit, compute
the costs, and keep the cheapest parameter set at that C (ties broken by
smallest online client computation). Unlike find_best_c.py, which searches
every C in [1, C_sat] for the single best one, this reports one row per C
you ask for.

Everything runs in this process -- no subprocesses, no result files, no
spreadsheets, no plots. Runs under a plain Python interpreter; nothing
here needs sage.

Usage:
    python -m param_search.comm_vs_c --l 384 --rho 3
    python -m param_search.comm_vs_c --l 384 --rho 3 --unit KiB
    python -m param_search.comm_vs_c --l 384 --rho 3 --n 2048 --q-62bit
    python -m param_search.comm_vs_c --l 384 --rho 3 --c-values 1,10,100
    python -m param_search.comm_vs_c --l 384 --rho 3 --save-json
"""

import argparse
import glob
import json
import os

from param_search.find_best_c import (
    DEFAULT_UNIT,
    N_LATTICE_CHOICES,
    OUTPUT_UNITS,
    Q_BITS_LIMIT,
)
from param_search.search_core import (
    DEFAULT_DFR_LIMIT,
    DEFAULT_N_NUM_DOCS,
    Problem,
    best_candidate,
    candidate_result_dict,
    load_secure_tuples,
    online_total_comm_bits,
    result_filename,
)
from utils import bits_to_unit, q_in_bits

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FLAT_RESULTS_DIR = os.path.join(BASE_DIR, "results")

DEFAULT_C_VALUES = [
    1, 2, 3, 4, 5, 10, 20, 25, 30, 40, 45, 50, 75, 79, 100, 131, 300, 393,
    785, 1570,
]


def costs_for_c_values(problem, tuples, c_values, max_q_bits=None, progress=True):
    """[(C, candidate)] for every C that produced a feasible parameter set,
    in the order given. C values with no feasible set are left out."""
    rows = []
    for i, C in enumerate(c_values, start=1):
        if progress:
            print(f"  [{i}/{len(c_values)}] C={C} ...", end="\r", flush=True)

        candidate = best_candidate(problem, tuples, C, max_q_bits)
        if candidate is not None:
            rows.append((C, candidate))

    if progress:
        print(" " * 40, end="\r")  # clear the progress line
    return rows


def default_out_dir(l, rho, N, n_lattice, q_62bit):
    """results/comm_vs_c_<config>/ -- the filters are part of the name, so
    runs that select different parameter sets don't overwrite each other."""
    name = f"comm_vs_c_l={l}_rho={rho}_N={N}"
    if n_lattice is not None:
        name += f"_n={n_lattice}"
    if q_62bit:
        name += f"_q{Q_BITS_LIMIT}bit"
    return os.path.join(FLAT_RESULTS_DIR, name)


def save_results(rows, problem, lambda_min, out_dir):
    """One JSON per cluster count, in the same schema find_precise_q.py
    writes, named C=<C>_<the usual result file name>. The file name alone
    doesn't encode C, hence the prefix: two cluster counts can otherwise
    land on identical names.

    Only files this script would have written itself (C=*.json) are cleared
    first, so a stale result from an earlier, longer --c-values run can't
    masquerade as part of this one -- anything else in the folder is left
    alone."""
    os.makedirs(out_dir, exist_ok=True)

    stale = glob.glob(os.path.join(out_dir, "C=*.json"))
    for path in stale:
        os.remove(path)
    if stale:
        print(f"Cleared {len(stale)} result file(s) from an earlier run in {out_dir}")

    for C, candidate in rows:
        data = candidate_result_dict(problem, candidate, lambda_min)
        filename = "C={}_{}".format(C, result_filename(
            candidate.tuple_.LAMBDA, candidate.tuple_.n, candidate.q,
            candidate.tuple_.sigma, candidate.costs['B_ks'],
            candidate.costs['B_prime'], problem.l, problem.rho,
            candidate.costs['DFR'],
        ))
        with open(os.path.join(out_dir, filename), "w") as f:
            json.dump(data, f, indent=4)

    print(f"Wrote {len(rows)} parameter set(s) to {out_dir}")


def print_coordinates(rows, unit):
    """The (C, cost) list, columns aligned on the widest entry."""
    costs = [bits_to_unit(online_total_comm_bits(c.costs), unit) for _, c in rows]
    c_width = max((len(str(C)) for C, _ in rows), default=1)
    cost_width = max((len(f"{cost:.2f}") for cost in costs), default=1)

    for (C, _), cost in zip(rows, costs):
        print(f"    ({C:>{c_width}}, {cost:>{cost_width}.2f})")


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
        "--c-values", type=str, default=None, dest="c_values",
        help="Comma-separated cluster counts. Defaults to "
             + ",".join(str(c) for c in DEFAULT_C_VALUES),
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
        "--details", action="store_true", dest="details",
        help="Also print the winning parameter set per C (n, q, r, B's)",
    )
    ap.add_argument(
        "--save-json", action="store_true", dest="save_json",
        help="Save the winning parameter set per C as JSON, in the same "
             "schema find_precise_q.py writes",
    )
    ap.add_argument(
        "--out-dir", type=str, default=None, dest="out_dir",
        help="Where --save-json writes (default: "
             "results/comm_vs_c_l=..._rho=..._N=...)",
    )
    args = ap.parse_args()

    c_values = (
        [int(x) for x in args.c_values.split(",")]
        if args.c_values is not None
        else DEFAULT_C_VALUES
    )

    secure_params_dir = os.path.join(BASE_DIR, f"secureparams{args.lambda_min}")
    tuples = load_secure_tuples(secure_params_dir, n=args.n_lattice)
    if not tuples:
        raise SystemExit(
            f"No (n, q, sigma) tuples in {secure_params_dir}"
            + (f" with n={args.n_lattice}" if args.n_lattice is not None else "")
        )

    problem = Problem(l=args.l, rho=args.rho, N=args.N, DFR_limit=args.dfr_limit)
    max_q_bits = Q_BITS_LIMIT if args.q_62bit else None

    print(f"l={args.l}, rho={args.rho}, N={args.N}, DFR_limit={args.dfr_limit:.1e}")
    print(f"{len(tuples)} (n, q, sigma) tuple(s), "
          f"n={args.n_lattice if args.n_lattice is not None else 'any'}, "
          f"q {'< 2^' + str(Q_BITS_LIMIT) if args.q_62bit else 'unrestricted'}")
    print(f"{len(c_values)} cluster count(s)\n")

    rows = costs_for_c_values(problem, tuples, c_values, max_q_bits)

    if not rows:
        raise SystemExit(
            "No feasible parameter set at any of the given cluster counts."
        )

    if args.save_json:
        out_dir = args.out_dir or default_out_dir(
            args.l, args.rho, args.N, args.n_lattice, args.q_62bit)
        save_results(rows, problem, args.lambda_min, out_dir)
        print()
    elif args.out_dir is not None:
        print("Note: --out-dir has no effect without --save-json.\n")

    if args.details:
        print(f"{'C':>8}{f'online comm ({args.unit})':>22}{'n':>7}{'q bits':>8}"
              f"{'r':>4}{'B_RGSW':>9}{'B_RLWE':>9}")
        for C, candidate in rows:
            cost = bits_to_unit(online_total_comm_bits(candidate.costs), args.unit)
            print(f"{C:>8}{cost:>22.2f}{candidate.tuple_.n:>7}"
                  f"{q_in_bits(candidate.q):>8}{candidate.r:>4}"
                  f"{candidate.costs['B_prime']:>9}{candidate.costs['B_ks']:>9}")
        print()

    print(f"pgfplots coordinates (cluster count, online communication in {args.unit}):")
    print_coordinates(rows, args.unit)

    missing = [C for C in c_values if C not in {row[0] for row in rows}]
    if missing:
        print(f"\nNo feasible parameter set at C = "
              f"{', '.join(str(C) for C in missing)}.")

    best_C, best_candidate_ = min(
        rows, key=lambda row: online_total_comm_bits(row[1].costs))
    best_cost = bits_to_unit(online_total_comm_bits(best_candidate_.costs), args.unit)
    print(f"\nCheapest of these: C = {best_C}, {best_cost:.2f} {args.unit}")


if __name__ == "__main__":
    main()
